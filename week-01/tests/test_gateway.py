"""Contract tests: only the external HTTP provider is replaced.

Real request validation, adapters, retry/rate policies and SQLite run in every test.
The fixtures use the two different provider protocols, not the gateway's protocol.
"""

import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.config import Settings

MODELS = ["deepseek-v4-pro", "deepseek-v4-flash"]
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def settings(tmp_path, **overrides):
    return Settings(
        _env_file=None,
        **{
            "deepseek_api_key": "test-secret-never-return",
            "database_path": str(tmp_path / "gateway.sqlite3"),
            "retry_base_seconds": 0,
            "pro_rpm": 100,
            "flash_rpm": 100,
            **overrides,
        },
    )


def payload(model=MODELS[0], **extra):
    return {"model": model, "messages": [{"role": "user", "content": "你好"}], **extra}


def provider_response(protocol, text="你好", structured=False):
    if protocol == "responses":
        return {
            "id": "resp_test",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": text},
                    ],
                }
            ],
            "usage": {
                "input_tokens": 12,
                "output_tokens": 7,
                "total_tokens": 19,
                "input_tokens_details": {"cached_tokens": 4},
                "output_tokens_details": {"reasoning_tokens": 2},
            },
        }
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": (
            [{"type": "tool_use", "id": "tool_1", "name": "emit_json", "input": json.loads(text)}]
            if structured
            else [{"type": "text", "text": text}]
        ),
        "stop_reason": "tool_use" if structured else "end_turn",
        "usage": {
            "input_tokens": 8,
            "output_tokens": 7,
            "cache_read_input_tokens": 4,
            "cache_creation_input_tokens": 2,
        },
    }


def sse(events):
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


def stream_events(protocol, structured=False):
    text = '{"answer":"你好"}' if structured else "你好"
    if protocol == "responses":
        return [
            ("response.created", {"type": "response.created"}),
            (
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": text[:3]},
            ),
            (
                "response.output_text.delta",
                {"type": "response.output_text.delta", "delta": text[3:]},
            ),
            (
                "response.completed",
                {
                    "type": "response.completed",
                    "response": provider_response(protocol, text, structured),
                },
            ),
        ]
    block = (
        {"type": "tool_use", "id": "tool_1", "name": "emit_json", "input": {}}
        if structured
        else {"type": "text", "text": ""}
    )
    delta = (
        {"type": "input_json_delta", "partial_json": text}
        if structured
        else {"type": "text_delta", "text": text}
    )
    return [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "usage": {
                        "input_tokens": 8,
                        "output_tokens": 0,
                        "cache_read_input_tokens": 4,
                        "cache_creation_input_tokens": 2,
                    },
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": block},
        ),
        ("ping", {"type": "ping"}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": delta}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use" if structured else "end_turn"},
                "usage": {"output_tokens": 7},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]


def parse_events(response):
    return [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]


@pytest.mark.parametrize(
    "model,protocol,path",
    [
        (MODELS[0], "responses", "/responses"),
        (MODELS[1], "messages", "/anthropic/v1/messages"),
    ],
)
def test_protocol_routing_auth_and_token_categories(
    tmp_path, model, protocol, path, record_property
):
    def upstream(request):
        body = json.loads(request.content)
        assert request.url.path == path
        assert body["model"] == model
        if protocol == "responses":
            assert request.headers["authorization"] == "Bearer test-secret-never-return"
            assert body["input"][0]["role"] == "system"
            assert body["max_output_tokens"] == 1024
        else:
            assert request.headers["x-api-key"] == "test-secret-never-return"
            assert request.headers["anthropic-version"] == "2023-06-01"
            assert body["system"] == "做一个助教"
            assert all(m["role"] != "system" for m in body["messages"])
            assert body["max_tokens"] == 1024
        return httpx.Response(200, json=provider_response(protocol))

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/llm",
            json=payload(
                model,
                messages=[
                    {"role": "system", "content": "做一个助教"},
                    {"role": "user", "content": "你好"},
                ],
            ),
        )
        assert response.status_code == 200
        result = response.json()
        assert result["content"] == "你好"
        assert result["model"] == model
        assert result["protocol"] == protocol
        usage = result["usage"]
        assert usage["input_tokens"] == (12 if protocol == "responses" else 14)
        assert usage["total_tokens"] == (19 if protocol == "responses" else 21)
        assert usage["cache_read_tokens"] == 4
        assert usage["cache_write_tokens"] == (0 if protocol == "responses" else 2)
        assert usage["reasoning_tokens"] == (2 if protocol == "responses" else None)
        assert result["metrics"]["latency_ms"] >= result["metrics"]["ttft_ms"] >= 0
        assert result["metrics"]["ttft_kind"] == "response_complete"
        trace = client.get("/v1/traces").json()["data"][0]
        assert trace["request_id"] == result["request_id"]
        assert trace["status"] == "completed"
        assert trace["usage"] == usage
        assert "test-secret" not in json.dumps(trace)
        assert "你好" not in json.dumps(trace, ensure_ascii=False)
        metrics = client.get("/v1/metrics").json()["models"][model]
        assert metrics["calls"] == 1
        assert metrics["usage"]["total_tokens"] == usage["total_tokens"]
        record_property(
            "observation",
            json.dumps(
                {"model": model, "protocol": protocol, "usage": usage, "metrics": result["metrics"]}
            ),
        )


@pytest.mark.parametrize("model,protocol", list(zip(MODELS, ["responses", "messages"])))
@pytest.mark.parametrize("format_type", ["json_object", "json_schema"])
def test_structured_output_uses_protocol_schema_and_validates(
    tmp_path, model, protocol, format_type, record_property
):
    def upstream(request):
        body = json.loads(request.content)
        if protocol == "responses":
            assert body["text"]["format"]["type"] == format_type
            if format_type == "json_schema":
                assert body["text"]["format"]["schema"] == SCHEMA
        else:
            assert body["tool_choice"] == {"type": "tool", "name": "emit_json"}
            assert body["tools"][0]["name"] == "emit_json"
            assert "output_config" not in body
        return httpx.Response(200, json=provider_response(protocol, '{"answer":"你好"}', True))

    fmt = {"type": format_type}
    if format_type == "json_schema":
        fmt["json_schema"] = {"name": "answer", "schema": SCHEMA}
    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(model, response_format=fmt))
        assert response.status_code == 200
        assert response.json()["parsed"] == {"answer": "你好"}
        assert json.loads(response.json()["content"]) == response.json()["parsed"]
        record_property(
            "observation",
            json.dumps(
                {"model": model, "format": format_type, "parsed": response.json()["parsed"]}
            ),
        )


def test_prompt_version_immutable_substitution_and_persistence(tmp_path, record_property):
    def upstream(request):
        body = json.loads(request.content)
        assert body["input"][0]["content"] == "解释 SSE，面向 初学者。"
        return httpx.Response(200, json=provider_response("responses"))

    config = settings(tmp_path)
    with TestClient(create_app(config, httpx.MockTransport(upstream))) as client:
        prompt = {
            "name": "lesson",
            "version": "v2",
            "messages": [{"role": "user", "content": "解释 ${topic}，面向 ${audience}。"}],
        }
        assert client.post("/v1/prompts", json=prompt).status_code == 201
        assert client.post("/v1/prompts", json=prompt).status_code == 409
        response = client.post(
            "/v1/llm",
            json={
                "model": MODELS[0],
                "prompt": {
                    "name": "lesson",
                    "version": "v2",
                    "variables": {"topic": "SSE", "audience": "初学者"},
                },
            },
        )
        assert response.status_code == 200
        assert response.json()["prompt"] == {"name": "lesson", "version": "v2"}
    with TestClient(create_app(config, httpx.MockTransport(upstream))) as client:
        assert client.get("/v1/prompts/lesson/v2").json()["version"] == "v2"
        assert len(client.get("/v1/traces").json()["data"]) == 1
        record_property(
            "observation",
            json.dumps(
                {
                    "prompt": response.json()["prompt"],
                    "duplicate_version_status": 409,
                    "persisted_across_restart": True,
                }
            ),
        )


@pytest.mark.parametrize("model,protocol", list(zip(MODELS, ["responses", "messages"])))
@pytest.mark.parametrize("structured", [False, True])
def test_stream_sse_deltas_completion_usage_ttft(
    tmp_path, model, protocol, structured, record_property
):
    def upstream(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200,
            text=sse(stream_events(protocol, structured)),
            headers={"content-type": "text/event-stream"},
        )

    extra = {"response_format": {"type": "json_object"}} if structured else {}
    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(model, stream=True, **extra))
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = parse_events(response)
        assert events[-1]["type"] == "response.completed"
        assert events[0]["type"] == "content.delta"
        text = "".join(e["delta"] for e in events if e["type"] == "content.delta")
        assert text == ('{"answer":"你好"}' if structured else "你好")
        final = events[-1]
        assert final["usage"]["output_tokens"] == 7
        assert final["metrics"]["ttft_kind"] == "first_delta"
        assert final["metrics"]["latency_ms"] >= final["metrics"]["ttft_ms"] >= 0
        if structured:
            assert final["parsed"] == {"answer": "你好"}
        assert client.get("/v1/traces").json()["data"][0]["status"] == "completed"
        record_property(
            "observation",
            json.dumps(
                {
                    "model": model,
                    "structured": structured,
                    "event_types": [event["type"] for event in events],
                    "usage": final["usage"],
                    "metrics": final["metrics"],
                }
            ),
        )


def test_retry_transient_error_then_success_records_attempts(tmp_path):
    attempts = []

    def upstream(request):
        attempts.append(request)
        if len(attempts) < 3:
            return httpx.Response(503, json={"error": {"message": "private provider details"}})
        return httpx.Response(200, json=provider_response("responses"))

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload())
        assert response.status_code == 200
        assert response.json()["metrics"]["attempts"] == 3
        trace = client.get("/v1/traces").json()["data"][0]
        assert [a["error_code"] for a in trace["attempt_details"]] == [
            "UPSTREAM_UNAVAILABLE",
            "UPSTREAM_UNAVAILABLE",
            None,
        ]


@pytest.mark.parametrize("stream", [False, True])
def test_retry_max_three_retries_and_sanitized_error(tmp_path, stream, record_property):
    attempts = []

    def upstream(request):
        attempts.append(request)
        return httpx.Response(503, text="test-secret-never-return")

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(stream=stream))
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "UPSTREAM_UNAVAILABLE"
        assert len(attempts) == 4
        assert "test-secret" not in response.text
        trace = client.get("/v1/traces").json()["data"][0]
        assert trace["attempts"] == 4
        assert trace["status"] == "failed"
        record_property("observation", json.dumps(trace))


@pytest.mark.parametrize(
    "status,code,want_status",
    [
        (400, "UPSTREAM_BAD_REQUEST", 502),
        (401, "UPSTREAM_AUTH_ERROR", 502),
        (429, "UPSTREAM_RATE_LIMITED", 429),
    ],
)
def test_errors_http_mapping_and_nonretryable_failures(tmp_path, status, code, want_status):
    attempts = []

    def upstream(request):
        attempts.append(request)
        return httpx.Response(status, text="private")

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload())
        assert response.status_code == want_status
        assert response.json()["error"]["code"] == code
        assert len(attempts) == (4 if status == 429 else 1)


def test_rate_limit_independent_models_and_retry_after(tmp_path, record_property):
    def upstream(request):
        protocol = "responses" if request.url.path == "/responses" else "messages"
        return httpx.Response(200, json=provider_response(protocol))

    with TestClient(
        create_app(settings(tmp_path, pro_rpm=1), httpx.MockTransport(upstream))
    ) as client:
        assert client.post("/v1/llm", json=payload()).status_code == 200
        limited = client.post("/v1/llm", json=payload())
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "RATE_LIMITED"
        assert int(limited.headers["retry-after"]) > 0
        assert client.post("/v1/llm", json=payload(MODELS[1])).status_code == 200
        traces = client.get("/v1/traces").json()["data"]
        assert len(traces) == 3
        assert next(t for t in traces if t["error_code"] == "RATE_LIMITED")["attempts"] == 0
        record_property(
            "observation",
            json.dumps(
                {
                    "status": limited.status_code,
                    "retry_after": limited.headers["retry-after"],
                    "body": limited.json(),
                    "independent_flash_status": 200,
                }
            ),
        )


@pytest.mark.parametrize(
    "extra,code,status",
    [
        ({"model": "unknown"}, "MODEL_NOT_FOUND", 404),
        (
            {"prompt": {"name": "explain", "version": "missing", "variables": {}}},
            "PROMPT_NOT_FOUND",
            404,
        ),
        (
            {"prompt": {"name": "explain", "version": "v1", "variables": {}}},
            "PROMPT_VARIABLE_ERROR",
            400,
        ),
        (
            {
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "bad", "schema": {"type": "not_a_type"}},
                }
            },
            "INVALID_REQUEST",
            422,
        ),
        ({"messages": []}, "INVALID_REQUEST", 422),
        ({"max_tokens": 0}, "INVALID_REQUEST", 422),
    ],
)
def test_validation_rejects_before_upstream(tmp_path, extra, code, status):
    def upstream(request):
        pytest.fail("invalid request must not reach provider")

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(**extra))
        assert response.status_code == status
        assert response.json()["error"]["code"] == code


@pytest.mark.parametrize("text", ["not JSON", '{"answer":42}', '{"answer":"ok","extra":1}'])
def test_structured_invalid_result_never_succeeds(tmp_path, text):
    def upstream(request):
        return httpx.Response(200, json=provider_response("responses", text))

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/llm",
            json=payload(
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "a", "schema": SCHEMA},
                }
            ),
        )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "INVALID_STRUCTURED_OUTPUT"


@pytest.mark.parametrize("protocol,model", [("responses", MODELS[0]), ("messages", MODELS[1])])
def test_stream_truncated_after_delta_fails_without_retry(tmp_path, protocol, model):
    attempts = []

    def upstream(request):
        attempts.append(request)
        events = stream_events(protocol)[:-1]
        return httpx.Response(200, text=sse(events), headers={"content-type": "text/event-stream"})

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(model, stream=True))
        assert response.status_code == 200
        events = parse_events(response)
        assert events[-1]["type"] == "error"
        assert events[-1]["error"]["code"] == "UPSTREAM_PROTOCOL_ERROR"
        assert all(e["type"] != "response.completed" for e in events)
        assert len(attempts) == 1
        assert client.get("/v1/traces").json()["data"][0]["status"] == "failed"


def test_missing_key_is_actionable_not_mock_success(tmp_path):
    with TestClient(create_app(settings(tmp_path, deepseek_api_key=""))) as client:
        response = client.post("/v1/llm", json=payload())
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "PROVIDER_NOT_CONFIGURED"


def test_missing_usage_is_unknown_not_fabricated_zero(tmp_path):
    def upstream(request):
        body = provider_response("responses")
        body.pop("usage")
        return httpx.Response(200, json=body)

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        result = client.post("/v1/llm", json=payload()).json()
        assert result["usage"]["input_tokens"] is None
        assert result["usage"]["total_tokens"] is None
        assert result["usage"]["reported"] is False


def test_retry_exponential_backoff_is_visible_in_trace(tmp_path, record_property):
    attempts = []

    def upstream(request):
        attempts.append(request)
        if len(attempts) <= 3:
            return httpx.Response(503)
        return httpx.Response(200, json=provider_response("responses"))

    config = settings(tmp_path, retry_base_seconds=0.01)
    with TestClient(create_app(config, httpx.MockTransport(upstream))) as client:
        assert client.post("/v1/llm", json=payload()).status_code == 200
        trace = client.get("/v1/traces").json()["data"][0]
        delays = [a["backoff_ms"] for a in trace["attempt_details"]]
        assert 10 <= delays[0] <= 12
        assert 20 <= delays[1] <= 24
        assert 40 <= delays[2] <= 48
        assert delays[3] == 0
        record_property(
            "observation", json.dumps({"attempts": trace["attempts"], "backoff_ms": delays})
        )


def test_timeout_retry_and_unified_504(tmp_path):
    def upstream(request):
        raise httpx.ReadTimeout("private upstream URL and credentials", request=request)

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload())
        assert response.status_code == 504
        assert response.json()["error"]["code"] == "UPSTREAM_TIMEOUT"
        assert "private" not in response.text
        trace = client.get("/v1/traces").json()["data"][0]
        assert trace["attempts"] == 4


def test_stream_before_delta_can_retry_provider_error_event(tmp_path):
    attempts = []

    def upstream(request):
        attempts.append(request)
        events = (
            [("error", {"type": "error", "error": {"type": "overloaded_error"}})]
            if len(attempts) == 1
            else stream_events("messages")
        )
        return httpx.Response(200, text=sse(events), headers={"content-type": "text/event-stream"})

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(MODELS[1], stream=True))
        assert response.status_code == 200
        assert parse_events(response)[-1]["metrics"]["attempts"] == 2


def test_stream_structured_invalid_json_is_rejected_before_headers(tmp_path):
    def upstream(request):
        events = stream_events("responses")
        return httpx.Response(200, text=sse(events), headers={"content-type": "text/event-stream"})

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/llm", json=payload(stream=True, response_format={"type": "json_object"})
        )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "INVALID_STRUCTURED_OUTPUT"
        assert "content.delta" not in response.text


def test_stream_upstream_bytes_split_and_actual_first_delta_timing(tmp_path):
    class DelayedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            raw_events = stream_events("responses")
            first = sse(raw_events[:-1]).encode()
            # Split inside UTF-8 and SSE fields, as a real TCP connection can do.
            for index in range(0, len(first), 7):
                yield first[index : index + 7]
            await asyncio.sleep(0.025)
            yield sse(raw_events[-1:]).encode()

    def upstream(request):
        return httpx.Response(
            200, stream=DelayedStream(), headers={"content-type": "text/event-stream"}
        )

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(stream=True))
        final = parse_events(response)[-1]
        assert final["content"] == "你好"
        assert final["metrics"]["latency_ms"] - final["metrics"]["ttft_ms"] >= 20


def test_stream_cancel_closes_upstream_and_records_audit(tmp_path):
    from gateway.models import LLMRequest

    closed = []

    class EndlessStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield sse(stream_events("responses")[:2]).encode()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.append(True)

    def upstream(request):
        return httpx.Response(
            200, stream=EndlessStream(), headers={"content-type": "text/event-stream"}
        )

    async def exercise():
        app = create_app(settings(tmp_path), httpx.MockTransport(upstream))
        async with app.router.lifespan_context(app):
            events = app.state.gateway.events(LLMRequest(**payload(stream=True)), "cancel-test")
            first = await anext(events)
            assert first["type"] == "content.delta"
            await events.aclose()
            trace = app.state.store.traces()[0]
            assert trace["status"] == "cancelled"
            assert trace["error_code"] == "CLIENT_DISCONNECTED"
            assert closed == [True]

    asyncio.run(exercise())


def test_rate_limit_window_expires_and_concurrent_admission_is_atomic():
    from concurrent.futures import ThreadPoolExecutor

    from gateway.errors import GatewayError
    from gateway.policies import ModelLimiter

    now = [0.0]
    limiter = ModelLimiter({"pro": 1, "flash": 1}, window_seconds=60, clock=lambda: now[0])

    def call():
        try:
            limiter.check("pro")
            return 200
        except GatewayError as error:
            return error.status

    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(lambda _: call(), range(8)))
    assert statuses.count(200) == 1
    assert statuses.count(429) == 7
    limiter.check("flash")
    now[0] = 60.0
    assert call() == 200


@pytest.mark.parametrize("protocol,model", [("responses", MODELS[0]), ("messages", MODELS[1])])
def test_output_truncation_is_not_reported_as_success(tmp_path, protocol, model):
    def upstream(request):
        raw = provider_response(protocol)
        if protocol == "responses":
            raw["status"] = "incomplete"
        else:
            raw["stop_reason"] = "max_tokens"
        return httpx.Response(200, json=raw)

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(model))
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "OUTPUT_TRUNCATED"
        trace = client.get("/v1/traces").json()["data"][0]
        assert trace["usage"]["output_tokens"] == 7


def test_validation_remote_schema_ref_never_reaches_network(tmp_path):
    def upstream(request):
        pytest.fail("remote JSON Schema references must not be fetched")

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/llm",
            json=payload(
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "schema": {"type": "object", "$ref": "https://example.invalid/schema.json"}
                    },
                }
            ),
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_validation_malformed_json_uses_unified_error(tmp_path):
    with TestClient(create_app(settings(tmp_path))) as client:
        response = client.post(
            "/v1/llm", content="{bad-json", headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "INVALID_REQUEST"


def test_validation_missing_local_schema_ref_rejected_before_upstream(tmp_path):
    calls = []

    def upstream(request):
        calls.append(request)
        return httpx.Response(200, json=provider_response("responses", '{"answer":"ok"}'))

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/llm",
            json=payload(
                response_format={
                    "type": "json_schema",
                    "json_schema": {"schema": {"type": "object", "$ref": "#/$defs/missing"}},
                }
            ),
        )
        assert response.status_code == 422
        assert calls == []


def test_stream_initial_output_zero_is_not_complete_final_usage(tmp_path):
    def upstream(request):
        events = stream_events("messages")
        events[-2][1].pop("usage")
        return httpx.Response(200, text=sse(events), headers={"content-type": "text/event-stream"})

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(MODELS[1], stream=True))
        final = parse_events(response)[-1]
        assert final["type"] == "response.completed"
        assert final["usage"]["output_tokens"] is None
        assert final["usage"]["total_tokens"] is None
        trace = client.get("/v1/traces").json()["data"][0]
        assert trace["usage_complete"] is False


def test_stream_completed_text_mismatch_fails_instead_of_silent_truncation(tmp_path):
    def upstream(request):
        events = stream_events("responses")
        events[1][1]["delta"] = "你"
        events[2][1]["delta"] = ""
        return httpx.Response(200, text=sse(events), headers={"content-type": "text/event-stream"})

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(stream=True))
        events = parse_events(response)
        assert events[-1]["type"] == "error"
        assert events[-1]["error"]["code"] == "UPSTREAM_PROTOCOL_ERROR"
        assert all(event["type"] != "response.completed" for event in events)


@pytest.mark.parametrize("structured", [False, True])
def test_stream_disconnect_before_first_client_event_closes_upstream(tmp_path, structured):
    closed = []

    async def exercise():
        opened = asyncio.Event()

        class WaitingStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                opened.set()
                events = stream_events("responses", structured)
                # In structured mode a partial JSON delta is buffered before disconnect.
                yield sse(events[:2] if structured else events[:1]).encode()
                await asyncio.Event().wait()

            async def aclose(self):
                closed.append(True)

        def upstream(request):
            return httpx.Response(
                200, stream=WaitingStream(), headers={"content-type": "text/event-stream"}
            )

        app = create_app(settings(tmp_path), httpx.MockTransport(upstream))
        extra = {"response_format": {"type": "json_object"}} if structured else {}
        raw = json.dumps(payload(stream=True, **extra)).encode()
        body_sent = False

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            await opened.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/llm",
            "raw_path": b"/v1/llm",
            "root_path": "",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1234),
            "server": ("localhost", 8000),
        }
        async with app.router.lifespan_context(app):
            task = asyncio.create_task(app(scope, receive, send))
            done, _ = await asyncio.wait({task}, timeout=0.15)
            if not done:
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            assert done, "gateway kept upstream alive after pre-output disconnect"
            assert closed == [True]
            assert app.state.store.traces()[0]["status"] == "cancelled"

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "schema,text",
    [
        (
            {
                "type": "object",
                "$defs": {"value": {"type": "string"}},
                "properties": {"answer": {"$ref": "#/$defs/value"}},
                "required": ["answer"],
            },
            '{"answer":"ok"}',
        ),
        (
            {
                "type": "object",
                "$id": "https://example.invalid/local-schema",
                "$defs": {"value": {"$anchor": "value", "type": "string"}},
                "properties": {"answer": {"$ref": "#value"}},
                "required": ["answer"],
            },
            '{"answer":"ok"}',
        ),
        (
            {"type": "object", "properties": {"$ref": {"type": "string"}}, "required": ["$ref"]},
            '{"$ref":"literal data"}',
        ),
    ],
)
def test_structured_valid_local_refs_and_literal_ref_property(tmp_path, schema, text):
    def upstream(request):
        return httpx.Response(200, json=provider_response("responses", text))

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post(
            "/v1/llm",
            json=payload(
                response_format={"type": "json_schema", "json_schema": {"schema": schema}}
            ),
        )
        assert response.status_code == 200
        assert response.json()["parsed"] == json.loads(text)


@pytest.mark.parametrize("question", ["", "x" * 200_001], ids=["empty", "too_long"])
def test_prompt_invalid_rendered_message_returns_400_before_upstream(tmp_path, question):
    def upstream(request):
        pytest.fail("invalid rendered prompt must not reach provider")

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        template = {
            "name": "echo",
            "version": "v1",
            "messages": [{"role": "user", "content": "${question}"}],
        }
        assert client.post("/v1/prompts", json=template).status_code == 201
        response = client.post(
            "/v1/llm",
            json={
                "model": MODELS[0],
                "prompt": {"name": "echo", "version": "v1", "variables": {"question": question}},
            },
        )
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "PROMPT_VARIABLE_ERROR"
        trace = client.get("/v1/traces").json()["data"][0]
        assert trace["attempts"] == 0
        assert trace["error_code"] == "PROMPT_VARIABLE_ERROR"


@pytest.mark.parametrize("code", ["server_error", "rate_limit_exceeded"])
@pytest.mark.parametrize(
    "shape", ["flat_stream_error", "failed_stream_response", "failed_response"]
)
def test_retry_responses_code_based_transient_errors(tmp_path, code, shape):
    attempts = []
    streaming = shape != "failed_response"

    def upstream(request):
        attempts.append(request)
        if len(attempts) == 1:
            error = {"code": code, "message": "private provider details"}
            if shape == "flat_stream_error":
                events = [("error", {"type": "error", **error})]
            else:
                failed = provider_response("responses")
                failed.update(status="failed", error=error)
                if not streaming:
                    return httpx.Response(200, json=failed)
                events = [("response.failed", {"type": "response.failed", "response": failed})]
        elif not streaming:
            return httpx.Response(200, json=provider_response("responses"))
        else:
            events = stream_events("responses")
        return httpx.Response(200, text=sse(events), headers={"content-type": "text/event-stream"})

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        response = client.post("/v1/llm", json=payload(stream=streaming))
        assert response.status_code == 200
        result = parse_events(response)[-1] if streaming else response.json()
        assert result["content"] == "你好"
        assert result["metrics"]["attempts"] == 2
        assert len(attempts) == 2


@pytest.mark.parametrize("streaming", [False, True])
def test_structured_overflowing_number_is_rejected_with_failed_audit(tmp_path, streaming):
    raw_text = '{"n":1e999}'

    def upstream(request):
        if not streaming:
            return httpx.Response(200, json=provider_response("responses", raw_text))
        events = stream_events("responses", structured=True)
        events[1][1]["delta"] = raw_text
        events[2][1]["delta"] = ""
        events[-1][1]["response"] = provider_response("responses", raw_text)
        return httpx.Response(200, text=sse(events), headers={"content-type": "text/event-stream"})

    app = create_app(settings(tmp_path), httpx.MockTransport(upstream))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/llm", json=payload(stream=streaming, response_format={"type": "json_object"})
        )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "INVALID_STRUCTURED_OUTPUT"
        trace = client.get("/v1/traces").json()["data"][0]
        assert trace["status"] == "failed"
        assert trace["error_code"] == "INVALID_STRUCTURED_OUTPUT"
