"""协议适配层：把不同供应商的鉴权、请求、响应和 SSE 转换为统一的内部事件。

服务层只消费 Event，不直接处理 Responses / Messages 的原始字段。
"""

import json
import math
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from gateway.errors import GatewayError, protocol_error, provider_http_error
from gateway.models import Event, LLMRequest, Usage


def decode_json(raw):
    # Python 默认会接受 NaN / Infinity；它们不属于标准 JSON，这里显式拒绝。
    def invalid_constant(_):
        raise ValueError("Non-finite JSON value")

    def finite_float(value):
        # 1e999 不会触发 parse_constant，但 float 转换会溢出成 inf，必须另外检查。
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError("Non-finite JSON value")
        return parsed

    return json.loads(raw, parse_constant=invalid_constant, parse_float=finite_float)


def usage_responses(raw) -> Usage:
    # Responses 的 input_tokens 已包含缓存命中；cached_tokens 只是其中的子分类。
    if not isinstance(raw, dict):
        return Usage()
    input_tokens, output_tokens = raw.get("input_tokens"), raw.get("output_tokens")
    return Usage(
        reported=input_tokens is not None or output_tokens is not None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=(
            input_tokens + output_tokens
            if input_tokens is not None and output_tokens is not None
            else None
        ),
        cache_read_tokens=(raw.get("input_tokens_details") or {}).get("cached_tokens", 0),
        cache_write_tokens=0,
        reasoning_tokens=(raw.get("output_tokens_details") or {}).get("reasoning_tokens"),
    )


def usage_messages(raw) -> Usage:
    if not raw:
        return Usage()
    # Messages 的普通 input_tokens 不含缓存读写，要加回后才能与 Responses 比较。
    reads, writes = raw.get("cache_read_input_tokens", 0), raw.get("cache_creation_input_tokens", 0)
    plain_input, output = raw.get("input_tokens"), raw.get("output_tokens")
    total_input = plain_input + reads + writes if plain_input is not None else None
    return Usage(
        reported=plain_input is not None or output is not None,
        input_tokens=total_input,
        output_tokens=output,
        total_tokens=total_input + output
        if total_input is not None and output is not None
        else None,
        cache_read_tokens=reads,
        cache_write_tokens=writes,
        reasoning_tokens=raw.get("reasoning_tokens"),
    )


def retry_after_seconds(value):
    if not value:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            delay = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
        except (ValueError, TypeError, OverflowError):
            return None
    return max(0, min(delay, 60))


def check_http(response):
    if not response.is_success:
        raise provider_http_error(
            response.status_code, retry_after_seconds(response.headers.get("retry-after"))
        )


def stream_error(data):
    # Messages 把错误放在 error.type；Responses 使用 code，且 error 事件可以是平铺结构。
    error = data.get("error") or data
    kind = error.get("code") or error.get("type", "")
    status = {
        "overloaded_error": 503,
        "server_error": 503,
        "api_error": 503,
        "rate_limit_error": 429,
        "rate_limit_exceeded": 429,
        "authentication_error": 401,
    }.get(kind)
    return (
        provider_http_error(status)
        if status
        else GatewayError("UPSTREAM_ERROR", "上游报告生成失败。")
    )


async def read_sse(response) -> AsyncIterator[dict]:
    """按 SSE 的空行边界组装事件，网络分包边界不能作为事件边界。"""
    check_http(response)
    if "text/event-stream" not in response.headers.get("content-type", ""):
        raise protocol_error()
    lines = []
    size = 0
    async for line in response.aiter_lines():
        if line == "":
            if lines:
                data = decode_json("\n".join(lines))
                if not isinstance(data, dict):
                    raise protocol_error()
                yield data
                lines, size = [], 0
        elif line.startswith("data:"):
            value = line[5:].removeprefix(" ")
            size += len(value)
            if size > 2_000_000:
                raise protocol_error()
            lines.append(value)
        # 此处根据 JSON 的 type 路由；event/id/retry 字段和冒号开头的心跳不拼入正文。
    # 连接结束不等于正常完成：没有空行结束的最后一条事件仍是不完整数据。
    if lines:
        raise protocol_error()


class Adapter(ABC):
    """适配器共同契约：普通调用与流式调用都产出 Event 异步迭代器。"""

    protocol: str

    def __init__(self, client: httpx.AsyncClient, base_url: str, model: str, api_key: str):
        self.client, self.base_url = client, base_url.rstrip("/")
        self.model, self.api_key = model, api_key

    @abstractmethod
    async def events(self, request: LLMRequest) -> AsyncIterator[Event]:
        yield  # pragma: no cover


class ResponsesAdapter(Adapter):
    protocol = "responses"

    def body(self, request):
        # 对外统一叫 messages / max_tokens，在适配器内映射为该协议的字段名。
        body = {
            "model": self.model,
            "input": [m.model_dump() for m in request.messages],
            "stream": request.stream,
            "max_output_tokens": request.max_tokens,
            "temperature": request.temperature,
        }
        if request.response_format:
            fmt = request.response_format
            wire_format = {"type": fmt.type}
            if fmt.json_schema:
                wire_format.update(
                    name=fmt.json_schema.name, schema=fmt.json_schema.schema_, strict=True
                )
            body["text"] = {"format": wire_format}
            # JSON 模式还需要提示词明确要求 JSON，单独设置格式参数并不足够。
            body["input"].insert(0, {"role": "system", "content": "Return a JSON object only."})
        return body

    def finish(self, response):
        # HTTP 200 只说明请求传输成功，还要检查模型是否完整生成、截断或拒绝。
        status = response.get("status")
        if status == "incomplete":
            raise GatewayError("OUTPUT_TRUNCATED", "输出达到上限，无法作为完整结果返回。")
        if status == "failed":
            raise stream_error(response)
        if status != "completed":
            raise protocol_error()
        pieces = []
        for item in response["output"]:
            if item["type"] == "message":
                for part in item["content"]:
                    if part["type"] == "refusal":
                        raise GatewayError("MODEL_REFUSAL", "模型拒绝了本次请求。")
                    if part["type"] == "output_text":
                        pieces.append(part["text"])
        return "".join(pieces)

    async def events(self, request):
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            if not request.stream:
                response = await self.client.post(
                    f"{self.base_url}/responses", json=self.body(request), headers=headers
                )
                check_http(response)
                data = decode_json(response.content)
                usage = usage_responses(data.get("usage"))
                # 先交付用量：即使后续发现输出截断，审计仍能保留已产生的消耗。
                yield Event("usage", usage=usage)
                yield Event("done", text=self.finish(data), usage=usage, finish_reason="completed")
                return
            streamed_text = ""
            async with self.client.stream(
                "POST", f"{self.base_url}/responses", json=self.body(request), headers=headers
            ) as response:
                async for data in read_sse(response):
                    kind = data.get("type")
                    if kind == "response.output_text.delta":
                        streamed_text += data["delta"]
                        yield Event("delta", text=data["delta"])
                    elif kind in ("response.completed", "response.incomplete", "response.failed"):
                        final = data["response"]
                        usage = usage_responses(final.get("usage"))
                        yield Event("usage", usage=usage)
                        # 终态包含完整正文；与增量拼接核对，避免漏块后仍误报成功。
                        if self.finish(final) != streamed_text:
                            raise protocol_error()
                        yield Event("done", usage=usage, finish_reason="completed")
                        return
                    elif kind == "error":
                        raise stream_error(data)
                raise protocol_error()
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise protocol_error() from exc


class MessagesAdapter(Adapter):
    protocol = "messages"

    def body(self, request):
        # Messages 把 system 放在顶层，不能直接原样转发统一 messages 列表。
        messages = [m.model_dump() for m in request.messages if m.role != "system"]
        system = "\n\n".join(m.content for m in request.messages if m.role == "system")
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": request.stream,
        }
        if system:
            body["system"] = system
        if request.response_format:
            # DeepSeek 的 Messages 兼容接口不支持 output_config.format，改用工具 Schema。
            # 强制选择 emit_json 后，工具参数就是目标 JSON；网关无需实际执行这个工具。
            body["tools"] = [
                {
                    "name": "emit_json",
                    "description": "Return the requested JSON.",
                    "input_schema": request.response_format.output_schema(),
                }
            ]
            body["tool_choice"] = {"type": "tool", "name": "emit_json"}
            # 关闭思考模式，以兼容强制选择指定工具的请求方式。
            body["thinking"] = {"type": "disabled"}
        return body

    def finish(self, reason):
        if reason == "max_tokens":
            raise GatewayError("OUTPUT_TRUNCATED", "输出达到上限，无法作为完整结果返回。")
        if reason not in ("end_turn", "tool_use", "stop_sequence"):
            raise protocol_error()

    async def events(self, request):
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        try:
            if not request.stream:
                response = await self.client.post(
                    f"{self.base_url}/v1/messages", json=self.body(request), headers=headers
                )
                check_http(response)
                data = decode_json(response.content)
                usage = usage_messages(data.get("usage"))
                yield Event("usage", usage=usage)
                self.finish(data.get("stop_reason"))
                if request.response_format:
                    tools = [
                        c
                        for c in data["content"]
                        if c["type"] == "tool_use" and c.get("name") == "emit_json"
                    ]
                    if len(tools) != 1 or data.get("stop_reason") != "tool_use":
                        raise protocol_error()
                    text = json.dumps(tools[0]["input"], ensure_ascii=False, separators=(",", ":"))
                else:
                    text = "".join(c["text"] for c in data["content"] if c["type"] == "text")
                yield Event("done", text=text, usage=usage, finish_reason=data["stop_reason"])
                return

            usage_raw, blocks, tool_count = {}, {}, 0
            reason, started = None, False
            async with self.client.stream(
                "POST", f"{self.base_url}/v1/messages", json=self.body(request), headers=headers
            ) as response:
                async for data in read_sse(response):
                    kind = data.get("type")
                    if kind == "message_start":
                        started = True
                        usage_raw.update(data["message"].get("usage") or {})
                        # 开头的 output_tokens=0 不是最终消耗；若结尾未披露，保留未知值。
                        usage_raw.pop("output_tokens", None)
                        yield Event("usage", usage=usage_messages(usage_raw))
                    elif kind == "content_block_start":
                        block = data["content_block"]
                        blocks[data["index"]] = block
                        if block["type"] == "tool_use" and block.get("name") == "emit_json":
                            tool_count += 1
                        if (
                            not request.response_format
                            and block["type"] == "text"
                            and block["text"]
                        ):
                            yield Event("delta", text=block["text"])
                    elif kind == "content_block_delta":
                        delta = data["delta"]
                        # index 对应块类型，避免把思考块、普通文本和工具参数混在一起。
                        block = blocks[data["index"]]
                        if request.response_format:
                            if (
                                delta["type"] == "input_json_delta"
                                and block.get("name") == "emit_json"
                            ):
                                yield Event("delta", text=delta["partial_json"])
                        elif delta["type"] == "text_delta":
                            yield Event("delta", text=delta["text"])
                    elif kind == "message_delta":
                        reason = data["delta"].get("stop_reason") or reason
                        # 这里是累计用量快照，应该覆盖旧值，逐块相加会重复统计 Token。
                        usage_raw.update(data.get("usage") or {})
                        yield Event("usage", usage=usage_messages(usage_raw))
                    elif kind == "message_stop":
                        if not started or (request.response_format and tool_count != 1):
                            raise protocol_error()
                        self.finish(reason)
                        if request.response_format and reason != "tool_use":
                            raise protocol_error()
                        yield Event("done", usage=usage_messages(usage_raw), finish_reason=reason)
                        return
                    elif kind == "error":
                        raise stream_error(data)
                raise protocol_error()
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise protocol_error() from exc
