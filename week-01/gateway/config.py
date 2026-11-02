"""集中读取环境变量；公开模型名的路由固定，上游模型名与地址可独立配置。"""

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # 固定从作业根目录读取 .env，避免从不同工作目录启动时找错配置文件。
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # SecretStr 会隐藏配置对象 repr 中的密钥，减少调试输出时意外暴露的风险。
    deepseek_api_key: SecretStr = SecretStr("")
    responses_base_url: str = "https://api.deepseek.com"
    messages_base_url: str = "https://api.deepseek.com/anthropic"
    pro_model: str = "deepseek-v4-pro"
    flash_model: str = "deepseek-v4-flash"
    database_path: str = str(ROOT / "data/gateway.sqlite3")
    request_timeout_seconds: float = Field(default=120, gt=0)
    # 这里限制的是“首次失败后的重试次数”，不是总尝试次数。
    max_retries: int = Field(default=3, ge=0, le=3)
    retry_base_seconds: float = Field(default=0.25, ge=0, le=10)
    pro_rpm: int = Field(default=20, ge=1)
    flash_rpm: int = Field(default=60, ge=1)
    rate_window_seconds: float = Field(default=60, gt=0)
