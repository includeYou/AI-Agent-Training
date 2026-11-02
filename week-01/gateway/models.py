"""网关自己的数据契约：请求、模板引用、结构化格式、用量与内部事件。"""

from dataclasses import dataclass
from typing import Literal

from jsonschema import exceptions, validators
from pydantic import BaseModel, ConfigDict, Field, model_validator
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012


class StrictModel(BaseModel):
    # 拒绝拼错或不支持的字段，避免调用方以为某项参数生效，实际上却被静默忽略。
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Message(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=200_000)


class SchemaSpec(StrictModel):
    name: str = Field(default="result", pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    # 对外仍使用 schema；Python 属性加下划线，避免与 BaseModel 的同名方法冲突。
    schema_: dict = Field(alias="schema")

    @model_validator(mode="after")
    def valid_schema(self):
        try:
            validators.validator_for(self.schema_).check_schema(self.schema_)
        except exceptions.SchemaError as exc:
            raise ValueError("无效 JSON Schema") from exc
        if self.schema_.get("type") != "object":
            raise ValueError("统一结构化输出要求顶层 type=object")

        # 在调用模型前检查引用目标，避免先付费生成、再发现 Schema 本身无效。
        # Registry 不配置网络加载；只遍历真正的子 Schema，属性名 "$ref" 仍可作为数据。
        resource = Resource.from_contents(self.schema_, default_specification=DRAFT202012)
        registry = Registry().with_resource("urn:gateway:schema", resource).crawl()

        def check_refs(current, resolver):
            resolver = resolver.in_subresource(current)
            if isinstance(current.contents, dict):
                for key in ("$ref", "$dynamicRef", "$recursiveRef"):
                    value = current.contents.get(key)
                    if value is not None:
                        if not isinstance(value, str) or not value.startswith("#"):
                            raise ValueError("只允许文档内 JSON Schema 引用")
                        try:
                            resolver.lookup(value)
                        except Unresolvable as exc:
                            raise ValueError("JSON Schema 引用目标不存在") from exc
            for child in current.subresources():
                check_refs(child, resolver)

        check_refs(resource, registry.resolver("urn:gateway:schema"))
        return self


class ResponseFormat(StrictModel):
    type: Literal["json_object", "json_schema"]
    json_schema: SchemaSpec | None = None

    @model_validator(mode="after")
    def consistent(self):
        if (self.type == "json_schema") != (self.json_schema is not None):
            raise ValueError("json_schema 类型必须且只能提供 json_schema 定义")
        return self

    def output_schema(self):
        return self.json_schema.schema_ if self.json_schema else {"type": "object"}


class PromptRef(StrictModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    version: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    variables: dict[str, str] = Field(default_factory=dict)


class PromptCreate(StrictModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    version: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")
    messages: list[Message] = Field(min_length=1, max_length=100)


class LLMRequest(StrictModel):
    model: str = Field(min_length=1, max_length=128)
    messages: list[Message] = Field(default_factory=list, max_length=100)
    prompt: PromptRef | None = None
    stream: bool = False
    response_format: ResponseFormat | None = None
    max_tokens: int = Field(default=1024, ge=1, le=16384)
    temperature: float = Field(default=0.7, ge=0, le=2)

    @model_validator(mode="after")
    def has_input(self):
        if not self.messages and self.prompt is None:
            raise ValueError("messages 或 prompt 至少提供一个")
        return self


class Usage(BaseModel):
    """统一 Token 口径：None 表示上游未披露，0 表示明确报告为零。"""

    reported: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None


@dataclass
class Event:
    """适配器内部事件；delta 是正文增量，usage 是快照，done 才表示正常结束。"""

    kind: Literal["delta", "usage", "done"]
    text: str = ""
    usage: Usage | None = None
    finish_reason: str | None = None


def total_usage(items: list[Usage]) -> dict:
    """只汇总已知用量；缓存属于输入子集，reasoning 属于输出子集，不能再次加到 total。"""
    known = [item for item in items if item.reported]
    result = Usage(reported=bool(known)).model_dump()
    for key in result:
        if key != "reported":
            values = [getattr(item, key) for item in known if getattr(item, key) is not None]
            result[key] = sum(values) if values else None
    return result
