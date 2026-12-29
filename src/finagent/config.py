"""Runtime configuration. Every value can be set through the environment or a .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EMBEDDING_DIM = 384  # shared by bge-small and by text-embedding-3-small when asked for 384 dimensions


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://finagent:finagent@localhost:5432/finagent"
    cache_dir: Path = Path.home() / ".cache" / "finagent"

    # The SEC asks automated clients to identify themselves: set this to "Your Name you@example.com".
    sec_user_agent: str = "FinancialResearchAgent research-client"

    # All keys are optional. Without them the system uses keyless sources and rule-based writing.
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-6-luna"
    openai_embedding_model: str = "text-embedding-3-small"
    tavily_api_key: SecretStr | None = None
    fred_api_key: SecretStr | None = None

    embedding_provider: Literal["local", "openai", "hash"] = "local"
    local_embedding_model: str = "BAAI/bge-small-en-v1.5"

    max_revisions: int = 2  # how often the writer may repair claims the verifier rejected
    equity_risk_premium: float = 0.045
    benchmark: str = "SPY"

    api_key: SecretStr | None = None  # when set, the REST API requires it in the X-API-Key header
    api_url: str = "http://localhost:8000"  # where the dashboard finds the API

    @field_validator("openai_api_key", "tavily_api_key", "fred_api_key", "api_key", mode="before")
    @classmethod
    def _blank_is_unset(cls, value):
        return value or None


@lru_cache
def get_settings() -> Settings:
    return Settings()
