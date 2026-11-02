"""HTTP 入口：校验统一请求，将内部事件包装为 JSON 响应或 SSE。"""

import asyncio
import json
from contextlib import aclosing, asynccontextmanager
from uuid import uuid4

import httpx
from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from gateway.config import Settings
from gateway.errors import GatewayError
from gateway.models import LLMRequest, PromptCreate
from gateway.service import Gateway
from gateway.storage import Store


def encode_sse(event):
    # 一个 SSE 事件以空行结尾；event 是类型，data 是完整的一行 JSON。
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False, allow_nan=False)}\n\n"


def create_app(settings: Settings | None = None, transport=None):
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        # 整个应用共用连接池和 Store，避免每次请求都创建网络连接池和数据库连接。
        store = Store(config.database_path)
        try:
            async with httpx.AsyncClient(
                timeout=config.request_timeout_seconds,
                transport=transport,
                trust_env=False,
            ) as client:
                app.state.store = store
                app.state.gateway = Gateway(config, store, client)
                yield
        finally:
            store.close()

    app = FastAPI(title="第一周 · LLM 统一模型调用服务", version="0.1.0", lifespan=lifespan)

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        # 由网关生成请求 ID，并同时放入响应头与审计，便于定位同一次调用。
        request.state.request_id = uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(GatewayError)
    async def gateway_error(request: Request, exc: GatewayError):
        headers = (
            {"Retry-After": str(max(1, int(exc.retry_after)))}
            if exc.retry_after is not None
            else None
        )
        return JSONResponse(
            exc.body(request.state.request_id), status_code=exc.status, headers=headers
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        # 校验错误不回显原始输入，避免将用户消息或敏感字段带进错误响应。
        error = GatewayError("INVALID_REQUEST", "请求格式无效，请查看 /docs 中的接口定义。", 422)
        return JSONResponse(error.body(request.state.request_id), status_code=422)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "provider_configured": bool(config.deepseek_api_key.get_secret_value().strip()),
        }

    @app.get("/v1/models")
    async def models():
        return {
            "data": [
                {"model": name, "protocol": adapter.protocol, "provider_model": adapter.model}
                for name, adapter in app.state.gateway.adapters.items()
            ]
        }

    @app.post("/v1/llm")
    async def llm(body: LLMRequest, request: Request):
        events = app.state.gateway.events(body, request.state.request_id)
        if not body.stream:
            # 非流式也消费同一条事件链，只将最终结果作为一次 JSON 响应返回。
            async with aclosing(events):
                async for event in events:
                    if event["type"] == "response.completed":
                        return event

        # 先预取首个可输出事件，再发送响应头；这样早期错误还能返回正确的 4xx/5xx。
        # 预取时 StreamingResponse 尚未接管连接，必须主动监听客户端断开。
        async def wait_disconnect():
            while (await request.receive())["type"] != "http.disconnect":
                pass

        first_task = asyncio.create_task(anext(events))
        disconnect_task = asyncio.create_task(wait_disconnect())
        try:
            completed, _ = await asyncio.wait(
                {first_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED
            )
            if disconnect_task in completed:
                # 客户端可能在等首 Token 或缓冲 JSON 时离开，及时取消上游以免继续消耗。
                first_task.cancel()
                await asyncio.gather(first_task, return_exceptions=True)
                await events.aclose()
                return Response(status_code=499)
            first = first_task.result()
        except BaseException:
            first_task.cancel()
            await asyncio.gather(first_task, return_exceptions=True)
            await events.aclose()
            raise
        finally:
            disconnect_task.cancel()
            await asyncio.gather(disconnect_task, return_exceptions=True)

        async def stream():
            async with aclosing(events):
                yield encode_sse(first)
                try:
                    async for event in events:
                        yield encode_sse(event)
                except GatewayError as exc:
                    # 此时 HTTP 200 已发出，无法改状态码；用 SSE error 告知调用方失败。
                    yield encode_sse({"type": "error", **exc.body(request.state.request_id)})

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/v1/prompts")
    async def prompts():
        return {"data": app.state.store.list_prompts()}

    @app.post("/v1/prompts", status_code=201)
    async def create_prompt(body: PromptCreate):
        return app.state.store.add_prompt(body)

    @app.get("/v1/prompts/{name}/{version}")
    async def prompt_version(name: str, version: str):
        return app.state.store.get_prompt(name, version)

    @app.get("/v1/traces")
    async def traces(limit: int = Query(default=50, ge=1, le=1000), model: str | None = None):
        return {"data": app.state.store.traces(limit, model)}

    @app.get("/v1/metrics")
    async def metrics():
        return app.state.store.metrics()

    return app


app = create_app()
