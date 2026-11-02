"""统一调用流程：组合模型路由、模板、限流、重试、输出校验与调用审计。"""

import asyncio
import time
from contextlib import aclosing
from datetime import UTC, datetime

import httpx
from jsonschema import validators

from gateway.adapters import MessagesAdapter, ResponsesAdapter, decode_json
from gateway.errors import GatewayError
from gateway.models import LLMRequest, Usage, total_usage
from gateway.policies import ModelLimiter, retry_delay


class Gateway:
    """服务层负责共用规则；具体 API 协议由 adapters 中的适配器处理。"""

    def __init__(self, config, store, client):
        self.config, self.store = config, store
        key = config.deepseek_api_key.get_secret_value()
        # 注册表实现按 model 动态路由；公开名称与 .env 中的上游实际模型名分开。
        self.adapters = {
            "deepseek-v4-pro": ResponsesAdapter(
                client, config.responses_base_url, config.pro_model, key
            ),
            "deepseek-v4-flash": MessagesAdapter(
                client, config.messages_base_url, config.flash_model, key
            ),
        }
        self.limiter = ModelLimiter(
            {"deepseek-v4-pro": config.pro_rpm, "deepseek-v4-flash": config.flash_rpm},
            config.rate_window_seconds,
        )

    def prepare(self, request):
        """先完成本地检查，再请求上游，避免无效模板等错误产生无谓调用。"""
        adapter = self.adapters.get(request.model)
        if adapter is None:
            raise GatewayError("MODEL_NOT_FOUND", "未知模型，请查看 GET /v1/models。", 404)
        if not self.config.deepseek_api_key.get_secret_value().strip():
            raise GatewayError("PROVIDER_NOT_CONFIGURED", "请在服务端配置 DEEPSEEK_API_KEY。", 503)
        # 模板提供前置消息，调用方可继续追加上下文；复制请求，避免修改原始输入。
        messages = (self.store.render(request.prompt) if request.prompt else []) + request.messages
        if not any(message.role == "user" for message in messages):
            raise GatewayError("INVALID_REQUEST", "至少需要一条 user 消息。", 422)
        # 限流在重试循环之外：一个用户请求占一个名额，内部重试不重复占用。
        self.limiter.check(request.model)
        return adapter, request.model_copy(update={"messages": messages})

    def validate_output(self, text, response_format):
        """模型侧格式约束之后再做服务端校验，成功返回的 parsed 才可信。"""
        if not response_format:
            return None
        try:
            parsed = decode_json(text)
            schema = response_format.output_schema()
            validator = validators.validator_for(schema)(schema)
            validator.validate(parsed)
            return parsed
        except Exception as exc:
            # JSON 解析或 Schema 校验失败时统一拒绝交付，不能把错误结果当作成功返回。
            raise GatewayError(
                "INVALID_STRUCTURED_OUTPUT", "模型输出未通过 JSON / Schema 校验。"
            ) from exc

    async def events(self, request: LLMRequest, request_id: str):
        # perf_counter 不受系统校时影响；计时从调用入口开始，包含本地处理和退避。
        started = time.perf_counter()
        # 仅保存诊断元数据，不把提示词变量、用户消息或生成正文写进审计。
        trace = {
            "request_id": request_id,
            "created_at": datetime.now(UTC).isoformat(),
            "model": request.model,
            "protocol": None,
            "stream": request.stream,
            "prompt": (
                {"name": request.prompt.name, "version": request.prompt.version}
                if request.prompt
                else None
            ),
            "status": "failed",
            "attempts": 0,
            "attempt_details": [],
            "latency_ms": 0,
            "ttft_ms": None,
            "ttft_kind": None,
            "error_code": None,
            "usage": Usage().model_dump(),
            "usage_complete": False,
        }
        # emitted 表示已向 HTTP 层交出正文；一旦为 True，就不能安全地从头重试。
        emitted = False
        try:
            adapter, prepared = self.prepare(request)
            trace["protocol"] = adapter.protocol
            # “最多重试 3 次”不含首次请求，因此最多进行 4 次上游尝试。
            for index in range(self.config.max_retries + 1):
                trace["attempts"] = index + 1
                attempt_start = time.perf_counter()
                attempt = {
                    "number": index + 1,
                    "error_code": None,
                    "latency_ms": 0,
                    "backoff_ms": 0,
                    "usage": Usage().model_dump(),
                }
                trace["attempt_details"].append(attempt)
                text, usage, finish_reason, done = "", Usage(), None, False
                error = None
                try:
                    # 提前退出或取消时关闭生成器，让适配器同时释放上游 HTTP 连接。
                    async with aclosing(adapter.events(prepared)) as events:
                        async for event in events:
                            if event.usage is not None:
                                # 适配器交付的是用量快照；每次尝试只保留最新值。
                                usage = event.usage
                            if event.text:
                                text += event.text
                                if len(text) > 2_000_000:
                                    raise GatewayError("OUTPUT_TOO_LARGE", "上游输出超过网关上限。")
                                if trace["ttft_ms"] is None:
                                    # 只在有文本/工具参数时记首块耗时，不把心跳算成 Token。
                                    # 非流式只能测到完整响应，故另标 response_complete 代理值。
                                    trace["ttft_ms"] = (time.perf_counter() - started) * 1000
                                    trace["ttft_kind"] = (
                                        "first_delta" if request.stream else "response_complete"
                                    )
                                if request.stream and not request.response_format:
                                    emitted = True
                                    yield {
                                        "type": "content.delta",
                                        "request_id": request_id,
                                        "model": request.model,
                                        "delta": event.text,
                                    }
                            if event.kind == "done":
                                finish_reason, done = event.finish_reason, True
                    if not done:
                        raise GatewayError("UPSTREAM_PROTOCOL_ERROR", "上游没有返回结束事件。")
                    parsed = self.validate_output(text, request.response_format)
                except GatewayError as exc:
                    error = exc
                except httpx.TimeoutException:
                    error = GatewayError("UPSTREAM_TIMEOUT", "上游响应超时。", 504, True)
                except httpx.RequestError:
                    error = GatewayError("UPSTREAM_UNAVAILABLE", "上游连接失败。", 503, True)
                finally:
                    attempt["latency_ms"] = (time.perf_counter() - attempt_start) * 1000
                    attempt["usage"] = usage.model_dump()

                if error:
                    attempt["error_code"] = error.code
                    if error.retryable and not emitted and index < self.config.max_retries:
                        # 同时满足“临时错误、尚未输出、还有次数”才重试，避免重复正文。
                        delay = retry_delay(
                            self.config.retry_base_seconds, index, error.retry_after
                        )
                        attempt["backoff_ms"] = delay * 1000
                        # 重新测量下一次尝试的首块；仍相对最初入口计时，包含此前等待。
                        trace["ttft_ms"], trace["ttft_kind"] = None, None
                        await asyncio.sleep(delay)
                        continue
                    raise error

                if request.stream and request.response_format:
                    # JSON 碎片不一定合法：先缓冲并校验，再通过 SSE 交付完整 JSON。
                    emitted = True
                    yield {
                        "type": "content.delta",
                        "request_id": request_id,
                        "model": request.model,
                        "delta": text,
                    }
                trace["status"] = "completed"
                trace["latency_ms"] = (time.perf_counter() - started) * 1000
                yield {
                    "type": "response.completed",
                    "request_id": request_id,
                    "model": request.model,
                    "protocol": adapter.protocol,
                    "content": text,
                    "parsed": parsed,
                    "finish_reason": finish_reason,
                    "usage": usage.model_dump(),
                    "prompt": trace["prompt"],
                    "metrics": {
                        key: trace[key]
                        for key in ("attempts", "latency_ms", "ttft_ms", "ttft_kind")
                    },
                }
                return
        except GatewayError as exc:
            trace["error_code"] = exc.code
            raise
        except (asyncio.CancelledError, GeneratorExit):
            # 取消不应触发重试；继续抛出，保证断开信号沿调用链传递并释放资源。
            if trace["status"] != "completed":
                trace["status"], trace["error_code"] = "cancelled", "CLIENT_DISCONNECTED"
            raise
        except Exception as exc:
            trace["error_code"] = "INTERNAL_ERROR"
            raise GatewayError(
                "INTERNAL_ERROR", "服务内部错误，请通过 request_id 排查。", 500
            ) from exc
        finally:
            # 成功、失败、429、取消都走这里；失败尝试已披露的 Token 也要计入审计。
            trace["latency_ms"] = (time.perf_counter() - started) * 1000
            usages = [Usage(**a["usage"]) for a in trace["attempt_details"]]
            trace["usage"] = total_usage(usages)
            # 已知用量合计不等于完整消耗：有一次尝试缺少用量，就明确标记不完整。
            trace["usage_complete"] = bool(usages) and all(
                u.reported and u.input_tokens is not None and u.output_tokens is not None
                for u in usages
            )
            self.store.save_trace(trace)
