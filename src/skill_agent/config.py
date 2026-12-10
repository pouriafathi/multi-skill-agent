"""Runtime configuration, loaded from environment variables and the local .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Free-tier OpenRouter models, all at most 35B total parameters (see README).
DEFAULT_ROUTER_MODEL = "google/gemma-4-26b-a4b-it:free"  # 25.2B total / 3.8B active MoE
DEFAULT_SKILL_MODEL = "google/gemma-4-31b-it:free"  # 30.7B dense
DEFAULT_BACKUP_MODEL = "nvidia/nemotron-3.5-lightning:free"  # 30B total / 3B active MoE


class MissingApiKeyError(RuntimeError):
    """Raised when a command needs the OpenRouter key but none is configured."""


class Settings(BaseSettings):
    """All tunables in one place. Each field can be set by an env var of the same name."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    router_model: str = DEFAULT_ROUTER_MODEL
    skill_model: str = DEFAULT_SKILL_MODEL
    escalation_model: str = DEFAULT_SKILL_MODEL
    backup_model: str | None = DEFAULT_BACKUP_MODEL

    request_timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)
    # Some providers reject system messages for Gemma; this folds them into the user turn.
    merge_system_prompt: bool = False

    log_level: str = "INFO"
    log_file: Path = Path("logs/agent.log")

    @field_validator("backup_model", mode="before")
    @classmethod
    def _empty_backup_disables_it(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    def require_api_key(self) -> str:
        """Return the API key, or raise an error that tells the user how to add it."""
        key = self.openrouter_api_key.get_secret_value().strip() if self.openrouter_api_key else ""
        if not key:
            raise MissingApiKeyError(
                "OPENROUTER_API_KEY is not set. Copy .env.example to .env and paste your key "
                "(free at https://openrouter.ai/keys)."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once per process."""
    return Settings()
