"""Runtime settings. Production startup is rejected until authentication exists."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_API_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="SIGMATE_",
        env_file=_API_ROOT / ".env",
        extra="ignore",
    )

    app_env: str = "development"
    database_url: str = (
        "postgresql+psycopg://sigmate:sigmate_dev_password@localhost:5432/sigmate"
    )
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origin_regex: str = Field(
        default=r"https?://(\[::1\]|localhost|127\.0\.0\.1)(:\d+)?$"
    )

    @field_validator("app_env")
    @classmethod
    def development_only(cls, value: str) -> str:
        if value != "development":
            raise ValueError(
                "JWT 인증이 구현되기 전에는 SIGMATE_APP_ENV=development 만 허용됩니다."
            )
        return value

    @field_validator("database_url")
    @classmethod
    def postgresql_url(cls, value: str) -> str:
        if not value.startswith("postgresql+psycopg://"):
            raise ValueError(
                "SIGMATE_DATABASE_URL은 postgresql+psycopg:// 로 시작해야 합니다."
            )
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
