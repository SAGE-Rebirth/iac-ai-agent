"""Runtime configuration. Every secret comes from the environment."""

from functools import lru_cache
from typing import Literal, Self

from cryptography.fernet import Fernet
from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=(".env", "../.env"), extra="ignore")

    environment: Literal["development", "production"] = "development"
    database_url: str = "postgresql+psycopg://groundplan:groundplan@localhost:5432/groundplan"
    # Fernet key that encrypts stored connection secrets.
    encryption_key: SecretStr
    allowed_origins: str = "http://localhost:8080,http://localhost:5173"
    cookie_secure: bool = True
    session_days: int = 14
    # Open sign-up lets strangers spend your model budget, so production has to ask for it.
    allow_signup: bool | None = None
    # Only enable behind a proxy that overwrites X-Real-IP.
    trust_proxy: bool = False

    # LLM. "auto" means live when a key is present, demo otherwise.
    llm_mode: Literal["auto", "demo", "live"] = "auto"
    llm_model: str = "gemini/gemini-3.8-flash"
    gemini_api_key: SecretStr | None = None
    llm_max_retries: int = 3
    agent_timeout_seconds: int = 300
    demo_delay_seconds: float = 1.2

    validator_url: str = "http://localhost:8090"
    validator_timeout_seconds: int = 240

    max_repairs: int = 3
    run_token_budget: int = 400_000
    default_monthly_runs: int = 50
    default_monthly_tokens: int = 5_000_000

    worker_poll_seconds: float = 1.0
    lease_seconds: int = 60
    max_run_attempts: int = 3

    @field_validator("gemini_api_key", "allow_signup", mode="before")
    @classmethod
    def blank_is_missing(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("encryption_key")
    @classmethod
    def valid_fernet_key(cls, value: SecretStr) -> SecretStr:
        try:
            Fernet(value.get_secret_value().encode())
        except ValueError as exc:
            raise ValueError("ENCRYPTION_KEY must be a Fernet key; run `make env`") from exc
        return value

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.llm_mode == "live" and self.gemini_api_key is None:
            raise ValueError("LLM_MODE=live needs GEMINI_API_KEY")
        if self.environment == "production" and not self.cookie_secure:
            raise ValueError("COOKIE_SECURE must be true in production")
        return self

    @property
    def effective_llm_mode(self) -> Literal["demo", "live"]:
        if self.llm_mode == "auto":
            return "live" if self.gemini_api_key else "demo"
        return self.llm_mode

    @property
    def signup_open(self) -> bool:
        return self.environment == "development" if self.allow_signup is None else self.allow_signup

    @property
    def origins(self) -> set[str]:
        return {o.strip().rstrip("/") for o in self.allowed_origins.split(",") if o.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from the environment
