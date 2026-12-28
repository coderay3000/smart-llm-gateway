from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "SmartLLM Gateway"
    app_env: str = "dev"
    log_level: str = "INFO"

    groq_api_key: str = ""
    gemini_api_key: str = ""

    groq_base_url: str = "https://api.groq.com/openai/v1"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"

    groq_model: str = ""
    gemini_model: str = ""

    request_timeout_seconds: float = 15.0
    max_retries: int = 2
    retry_backoff_base_seconds: float = 0.4
    cb_failure_threshold: int = 3
    cb_recovery_timeout_seconds: float = 30.0

    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600
    rate_limit_requests: int = 30
    rate_limit_window_seconds: int = 60

    database_url: str = (
        "postgresql+asyncpg://gateway:gateway@localhost:5432/smart_llm_gateway"
    )

    auth_enabled: bool = True
    gateway_api_keys: str = ""

    ml_model_path: str = "ml/router_model.joblib"
    ml_confidence_threshold: float = 0.55

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()