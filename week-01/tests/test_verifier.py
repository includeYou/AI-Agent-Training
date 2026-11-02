"""Exercise the real live verifier against a gateway with simulated upstream HTTP.

This is an offline contract test of the verification script, not real-model evidence.
"""

import json
from contextlib import nullcontext

import httpx
from fastapi.testclient import TestClient

from gateway.app import create_app
from scripts import verify
from tests.test_gateway import provider_response, settings, sse, stream_events


def test_live_verifier_checks_all_ten_gateway_scenarios_with_simulated_provider(
    tmp_path, monkeypatch
):
    def upstream(request):
        body = json.loads(request.content)
        protocol = "responses" if request.url.path == "/responses" else "messages"
        structured = "text" in body or "tools" in body
        if body["stream"]:
            return httpx.Response(
                200,
                text=sse(stream_events(protocol, structured)),
                headers={"content-type": "text/event-stream"},
            )
        text = '{"answer":"OK"}' if structured else "SSE 使用 HTTP 连接发送事件。"
        return httpx.Response(200, json=provider_response(protocol, text, structured))

    with TestClient(create_app(settings(tmp_path), httpx.MockTransport(upstream))) as client:
        monkeypatch.setattr(verify.httpx, "Client", lambda **kwargs: nullcontext(client))
        report = verify.live("http://offline-verifier-test")
        assert report["passed"] is True
        assert len(report["cases"]) == 10
        assert len(report["traces"]) == 10
        assert all(case["passed"] for case in report["cases"])


def test_live_verifier_reports_missing_key_as_failure(tmp_path, monkeypatch):
    with TestClient(create_app(settings(tmp_path, deepseek_api_key=""))) as client:
        monkeypatch.setattr(verify.httpx, "Client", lambda **kwargs: nullcontext(client))
        report = verify.live("http://offline-verifier-test")
        assert report["passed"] is False
        assert report["cases"] == []
        assert "DEEPSEEK_API_KEY" in report["error"]
