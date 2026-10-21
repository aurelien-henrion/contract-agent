"""Central configuration, read once from environment variables (and `.env`).

Keeping every setting here means the rest of the code never calls `os.getenv`
directly, and secrets only ever come from the environment, never from code.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The CUAD subset shipped with the repo (contract texts + gold labels).
CORPUS_DIR = PROJECT_ROOT / "data" / "cuad_subset"


@dataclass(frozen=True)
class Settings:
    llm_provider: str  # "azure_openai" or "anthropic"

    azure_endpoint: str | None
    azure_api_key: str | None
    azure_deployment: str | None
    azure_api_version: str

    anthropic_api_key: str | None
    anthropic_model: str

    # Optional manual prices (USD per million tokens) for the cost log.
    price_input_per_mtok: float | None
    price_output_per_mtok: float | None
    # Hard cap on tokens per day, checked before every LLM call.
    max_daily_tokens: int

    data_dir: Path
    app_access_code: str | None

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.sqlite"

    @property
    def usage_log_path(self) -> Path:
        return self.data_dir / "usage.jsonl"

    @property
    def model_label(self) -> str:
        """Human-readable name of the model in use (for logs and the UI)."""
        if self.llm_provider == "azure_openai":
            return f"azure_openai:{self.azure_deployment}"
        return f"anthropic:{self.anthropic_model}"


def _env(name: str, default: str | None = None) -> str | None:
    """Value of an environment variable; an empty value counts as not set."""
    value = os.getenv(name, "").strip()
    return value or default


def _number(name: str, default: str | None, kind: type):
    value = _env(name, default)
    if value is None:
        return None
    try:
        return kind(value)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {value!r}") from None


@lru_cache
def get_settings() -> Settings:
    """Load settings once. `.env` values never override real environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    provider = _env("LLM_PROVIDER", "azure_openai").lower()
    if provider not in {"azure_openai", "anthropic"}:
        raise ValueError(f"LLM_PROVIDER must be 'azure_openai' or 'anthropic', got {provider!r}")
    return Settings(
        llm_provider=provider,
        azure_endpoint=_env("AZURE_OPENAI_ENDPOINT"),
        azure_api_key=_env("AZURE_OPENAI_API_KEY"),
        azure_deployment=_env("AZURE_OPENAI_DEPLOYMENT"),
        azure_api_version=_env("OPENAI_API_VERSION", "v1"),
        anthropic_api_key=_env("ANTHROPIC_API_KEY"),
        anthropic_model=_env("ANTHROPIC_MODEL", "claude-opus-5-5"),
        price_input_per_mtok=_number("LLM_PRICE_INPUT_PER_MTOK", None, float),
        price_output_per_mtok=_number("LLM_PRICE_OUTPUT_PER_MTOK", None, float),
        max_daily_tokens=_number("MAX_DAILY_TOKENS", "2000000", int),
        data_dir=Path(_env("DATA_DIR", str(PROJECT_ROOT / "data"))),
        app_access_code=_env("APP_ACCESS_CODE"),
    )
