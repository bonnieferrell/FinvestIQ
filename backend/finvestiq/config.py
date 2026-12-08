"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_SECRET = "change-me-in-production-please-32b"


class Settings(BaseSettings):
    """Runtime configuration for FinvestIQ.

    Every field can be overridden with an environment variable prefixed
    with ``FINVESTIQ_`` (for example ``FINVESTIQ_DATABASE_URL``).
    """

    model_config = SettingsConfigDict(
        env_prefix="FINVESTIQ_",
        env_file=".env",
        extra="ignore",
    )

    app_name: str = "FinvestIQ"
    environment: str = "development"
    debug: bool = False
    api_prefix: str = "/api/v1"

    database_url: str = "sqlite:///./finvestiq.db"
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_eager: bool = True

    secret_key: str = DEFAULT_SECRET
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 60
    refresh_token_days: int = 7

    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]
    rate_limit_per_minute: int = 240
    risk_free_rate: float = 0.04
    trading_days: int = 252
    max_simulation_paths: int = 200_000

    @property
    def is_production(self) -> bool:
        return self.environment.lower() == "production"

    @model_validator(mode="after")
    def _check_production_safety(self) -> "Settings":
        """Refuse to start in production with development defaults."""
        if self.is_production:
            if self.secret_key == DEFAULT_SECRET or len(self.secret_key) < 32:
                raise ValueError("FINVESTIQ_SECRET_KEY must be set to a random value of at least 32 characters in production")
            if self.database_url.startswith("sqlite"):
                raise ValueError("FINVESTIQ_DATABASE_URL must point to PostgreSQL in production")
            if self.debug:
                raise ValueError("FINVESTIQ_DEBUG must be false in production")
            if self.celery_eager:
                raise ValueError("FINVESTIQ_CELERY_EAGER must be false in production so heavy jobs run on workers")
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached settings instance."""
    return Settings()
