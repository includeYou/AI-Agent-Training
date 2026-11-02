"""持久化模板版本与调用审计；服务重启后仍能读取历史数据。"""

import json
import sqlite3
import threading
from pathlib import Path
from string import Template

from pydantic import ValidationError

from gateway.config import ROOT
from gateway.errors import GatewayError
from gateway.models import Message, PromptCreate, PromptRef, Usage, total_usage


class Store:
    """用锁串行化短时 SQLite 操作，持锁期间不等待网络。"""

    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        # 用数据库联合主键保证 name/version 不重复，并发创建也无法覆盖已有版本。
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS prompts (
                name TEXT NOT NULL, version TEXT NOT NULL, body TEXT NOT NULL,
                PRIMARY KEY (name, version));
            CREATE TABLE IF NOT EXISTS traces (
                request_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, body TEXT NOT NULL);
        """)
        for raw in json.loads((ROOT / "prompts/examples.json").read_text()):
            prompt = PromptCreate.model_validate(raw)
            self.add_prompt(prompt, seed=True)

    def close(self):
        self.db.close()

    def add_prompt(self, prompt: PromptCreate, seed=False):
        # 创建模板时就拒绝非法占位符，避免等到调用模型时才暴露模板错误。
        if any(not Template(m.content).is_valid() for m in prompt.messages):
            raise GatewayError("PROMPT_VARIABLE_ERROR", "模板占位符无效，请使用 ${name}。", 400)
        with self.lock, self.db:
            try:
                self.db.execute(
                    "INSERT INTO prompts VALUES (?, ?, ?)",
                    (prompt.name, prompt.version, prompt.model_dump_json()),
                )
            except sqlite3.IntegrityError as exc:
                # 重启时允许跳过已导入的示例；用户重复发布已有版本则返回冲突。
                if not seed:
                    raise GatewayError(
                        "PROMPT_VERSION_EXISTS", "模板版本已存在，请创建新版本。", 409
                    ) from exc
        return prompt.model_dump()

    def get_prompt(self, name, version):
        with self.lock:
            row = self.db.execute(
                "SELECT body FROM prompts WHERE name=? AND version=?", (name, version)
            ).fetchone()
        if not row:
            raise GatewayError("PROMPT_NOT_FOUND", "模板或版本不存在。", 404)
        return json.loads(row[0])

    def list_prompts(self):
        with self.lock:
            rows = self.db.execute("SELECT body FROM prompts ORDER BY name, version").fetchall()
        return [json.loads(row[0]) for row in rows]

    def render(self, ref: PromptRef) -> list[Message]:
        prompt = self.get_prompt(ref.name, ref.version)
        templates = [Template(m["content"]) for m in prompt["messages"]]
        required = {key for template in templates for key in template.get_identifiers()}
        # 同时拒绝缺失与多余变量，帮助调用方发现拼写错误和模板版本不匹配。
        if required != ref.variables.keys():
            raise GatewayError("PROMPT_VARIABLE_ERROR", "模板变量缺失或包含未声明变量。", 400)
        # substitute 只做字符串替换，不执行表达式，也不递归解释变量内容中的占位符。
        try:
            return [
                Message(role=raw["role"], content=template.substitute(ref.variables))
                for raw, template in zip(prompt["messages"], templates)
            ]
        except ValidationError as exc:
            # 模板本身合法不代表替换后合法；空消息或超长内容属于调用参数错误。
            raise GatewayError(
                "PROMPT_VARIABLE_ERROR", "模板替换后的消息为空或超过长度限制。", 400
            ) from exc

    def save_trace(self, trace):
        with self.lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO traces VALUES (?, ?, ?)",
                (trace["request_id"], trace["created_at"], json.dumps(trace)),
            )

    def traces(self, limit=50, model=None):
        # 先按模型过滤，再截取最近 N 条；反过来会漏掉较早但符合条件的记录。
        where = "WHERE json_extract(body, '$.model') = ?" if model else ""
        params = (model, limit) if model else (limit,)
        with self.lock:
            rows = self.db.execute(
                f"SELECT body FROM traces {where} ORDER BY created_at DESC, rowid DESC LIMIT ?",
                params,
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def metrics(self):
        with self.lock:
            rows = self.db.execute("SELECT body FROM traces").fetchall()
        groups = {}
        for row in rows:
            trace = json.loads(row[0])
            groups.setdefault(trace["model"], []).append(trace)
        models = {}
        for model, traces in groups.items():
            # 没测到首块的请求不以 0 参与平均，否则会把 TTFT 指标人为拉低。
            ttfts = [t["ttft_ms"] for t in traces if t["ttft_ms"] is not None]
            models[model] = {
                "calls": len(traces),
                "completed": sum(t["status"] == "completed" for t in traces),
                "failed": sum(t["status"] == "failed" for t in traces),
                "cancelled": sum(t["status"] == "cancelled" for t in traces),
                "avg_latency_ms": sum(t["latency_ms"] for t in traces) / len(traces),
                "avg_ttft_ms": sum(ttfts) / len(ttfts) if ttfts else None,
                "usage": total_usage([Usage(**t["usage"]) for t in traces]),
                "calls_with_unknown_usage": sum(not t["usage_complete"] for t in traces),
            }
        return {"models": models}
