"""uv run python scripts/verify.py [--live --base-url http://127.0.0.1:8000]."""

import argparse
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import httpx
from jsonschema import ValidationError, validate

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"deepseek-v4-pro": "responses", "deepseek-v4-flash": "messages"}
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def offline(output):
    # 运行完整测试后解析 JUnit，将测试观测值写入报告；离线结果不代表真实模型连通。
    xml_path = output.with_suffix(".junit.xml")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", f"--junitxml={xml_path}"], cwd=ROOT, check=False
    )
    cases = []
    if xml_path.exists():
        for element in ET.parse(xml_path).iter("testcase"):
            case = {
                "name": element.get("name"),
                "seconds": float(element.get("time", "0")),
                "status": "passed",
            }
            for kind in ("failure", "error", "skipped"):
                if element.find(kind) is not None:
                    case["status"] = kind
            observation = element.find("properties/property[@name='observation']")
            if observation is not None:
                case["observation"] = json.loads(observation.get("value"))
            cases.append(case)
    checks = {
        "protocol_routing": "test_protocol_routing",
        "streaming": "test_stream_sse",
        "structured_output": "test_structured_output",
        "prompt_versions": "test_prompt_version",
        "observability": "test_protocol_routing",
        "retry": "test_retry_",
        "rate_limit": "test_rate_limit",
    }
    features = {}
    for feature, prefix in checks.items():
        matching = [case for case in cases if case["name"].startswith(prefix)]
        features[feature] = {
            "passed": bool(matching) and all(case["status"] == "passed" for case in matching),
            "evidence": [case["name"] for case in matching],
        }
    # 同时检查进程退出码和各功能的证据，避免“未运行测试”也被当作通过。
    passed = result.returncode == 0 and bool(cases) and all(f["passed"] for f in features.values())
    return {
        "mode": "offline",
        "provider": "httpx.MockTransport (no real model calls)",
        "passed": passed,
        "tests": len(cases),
        "features": features,
        "cases": cases,
        "junit": xml_path.name,
        "live_verified": False,
    }


def checked_json(response):
    if response.status_code >= 400:
        try:
            code = response.json().get("error", {}).get("code", "UNKNOWN")
        except ValueError:
            code = "NON_JSON_ERROR"
        raise ValueError(f"HTTP {response.status_code}: {code}")
    return response.json()


def live_stream(client, body):
    started, first_delta = time.perf_counter(), None
    deltas, final = [], None
    with client.stream("POST", "/v1/llm", json={**body, "stream": True}) as response:
        if response.status_code != 200:
            response.read()
            checked_json(response)
        require("text/event-stream" in response.headers.get("content-type", ""), "Expected SSE")
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if event["type"] == "error":
                raise ValueError(f"SSE error: {event['error']['code']}")
            if event["type"] == "content.delta":
                if first_delta is None:
                    first_delta = (time.perf_counter() - started) * 1000
                deltas.append(event["delta"])
            if event["type"] == "response.completed":
                final = event
    # HTTP 200 或连接结束都不代表生成成功，必须拿到完成事件并核对增量拼接结果。
    require(final is not None, "Stream ended without response.completed")
    require("".join(deltas) == final["content"], "SSE text does not match final content")
    return final, {"client_first_delta_ms": first_delta, "delta_count": len(deltas)}


def live(base_url):
    report = {
        "mode": "live",
        "base_url": base_url,
        "passed": False,
        "cases": [],
        "retry_and_rate_limit": "See offline.json for deterministic failure injection.",
    }
    try:
        with httpx.Client(base_url=base_url.rstrip("/"), timeout=180, trust_env=False) as client:
            health = checked_json(client.get("/health"))
            require(health["provider_configured"], "Gateway has no DEEPSEEK_API_KEY")
            report["model_config"] = checked_json(client.get("/v1/models"))["data"]
            request_ids = []
            # 每个模型验证五种场景，共十次真实调用；网络与模型用量均来自运行中的网关。
            for model, protocol in MODELS.items():
                for feature in ("basic", "stream", "structured", "structured_stream", "prompt"):
                    case = {"model": model, "feature": feature, "passed": False}
                    report["cases"].append(case)
                    body = {
                        "model": model,
                        "max_tokens": 4096,
                        "messages": [{"role": "user", "content": "只用一句话解释 SSE。"}],
                    }
                    if feature.startswith("structured"):
                        body["messages"][0]["content"] = '返回 JSON，answer 为字符串 "OK"。'
                        body["response_format"] = {
                            "type": "json_schema",
                            "json_schema": {"name": "answer", "schema": SCHEMA},
                        }
                    if feature == "prompt":
                        body.pop("messages")
                        body["prompt"] = {
                            "name": "explain",
                            "version": "v1",
                            "variables": {"topic": "SSE"},
                        }
                    if feature in ("stream", "structured_stream"):
                        result, stream_info = live_stream(client, body)
                        case.update(stream_info)
                        require(
                            result["metrics"]["ttft_kind"] == "first_delta", "Missing first delta"
                        )
                    else:
                        result = checked_json(client.post("/v1/llm", json=body))
                    require(result["protocol"] == protocol, "Wrong protocol route")
                    require(bool(result["content"]), "Empty model output")
                    require(result["usage"]["reported"], "No reported token usage")
                    require(result["usage"]["total_tokens"] is not None, "Incomplete token usage")
                    require(result["metrics"]["ttft_ms"] is not None, "No token timing")
                    require(
                        result["metrics"]["latency_ms"] >= result["metrics"]["ttft_ms"],
                        "Invalid token timing",
                    )
                    if feature.startswith("structured"):
                        validate(result["parsed"], SCHEMA)
                        require(json.loads(result["content"]) == result["parsed"], "JSON mismatch")
                    if feature == "prompt":
                        require(
                            result["prompt"] == {"name": "explain", "version": "v1"},
                            "Prompt version was not recorded",
                        )
                    case.update(passed=True, result=result)
                    request_ids.append(result["request_id"])
                    print(f"PASS live {model}: {feature}", flush=True)
            traces = checked_json(client.get("/v1/traces", params={"limit": 1000}))["data"]
            selected = [trace for trace in traces if trace["request_id"] in request_ids]
            require(len(selected) == len(request_ids), "Missing persisted traces")
            report["traces"] = selected
            report["metrics"] = checked_json(client.get("/v1/metrics"))
            report["passed"] = True
    except (httpx.HTTPError, ValueError, KeyError, TypeError, ValidationError) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        print(f"FAIL live: {report['error']}", file=sys.stderr)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Makes 10 real gateway calls (billable)."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / "evidence" / ("live.json" if args.live else "offline.json")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # 清理旧的 JUnit 文件，避免测试中断后误把上一次的通过记录当作本次证据。
    if not args.live:
        output.with_suffix(".junit.xml").unlink(missing_ok=True)
    report = live(args.base_url) if args.live else offline(output)
    report["generated_at"] = datetime.now(UTC).isoformat()
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{'PASS' if report['passed'] else 'FAIL'} {report['mode']}: {output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
