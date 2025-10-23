"""Runtime configuration for the synonym API service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()


def _int_from_env(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to default on failure."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    openai_embedding_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    )
    default_synonym_count: int = field(
        default_factory=lambda: _int_from_env("DEFAULT_SYNONYM_COUNT", 10)
    )
    max_synonym_count: int = field(default_factory=lambda: _int_from_env("MAX_SYNONYM_COUNT", 15))
    request_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("OPENAI_REQUEST_TIMEOUT", "15.0"))
    )

    @property
    def has_openai_credentials(self) -> bool:
        """Return True if an API key is configured."""
        return bool(self.openai_api_key)


@lru_cache()
def get_settings() -> Settings:
    """Settings singleton for dependency injection."""
    return Settings()
