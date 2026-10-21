"""Chat model factory: Azure OpenAI or Anthropic Claude, chosen by `LLM_PROVIDER`.

Azure OpenAI uses `ChatOpenAI` with Azure's "v1" API (`OPENAI_API_VERSION=v1`, the
default) or `AzureChatOpenAI` with a dated API version; Anthropic uses
`ChatAnthropic`. All three implement LangChain's `BaseChatModel` interface, so the
rest of the code (tool calling, structured output) is identical whichever is used.
Switching provider is a one-line change in `.env`, no code change.
"""

from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from contract_agent.config import Settings, get_settings
from contract_agent.usage import KNOWN_PRICES, UsageTracker


def _prices(settings: Settings) -> tuple[float, float] | None:
    if settings.price_input_per_mtok is not None and settings.price_output_per_mtok is not None:
        return settings.price_input_per_mtok, settings.price_output_per_mtok
    if settings.llm_provider == "anthropic":
        return KNOWN_PRICES.get(settings.anthropic_model)
    return KNOWN_PRICES.get(settings.azure_deployment or "")


@lru_cache
def get_usage_tracker() -> UsageTracker:
    settings = get_settings()
    return UsageTracker(
        log_path=settings.usage_log_path,
        max_daily_tokens=settings.max_daily_tokens,
        model_label=settings.model_label,
        prices=_prices(settings),
    )


def get_chat_model() -> BaseChatModel:
    """Build the configured chat model, with usage tracking attached.

    We do not set `temperature`: recent models (Claude 5.x, some Azure OpenAI
    reasoning models) reject non-default sampling parameters.
    """
    settings = get_settings()
    callbacks = [get_usage_tracker()]

    if settings.llm_provider == "azure_openai":
        missing = [
            name
            for name, value in {
                "AZURE_OPENAI_ENDPOINT": settings.azure_endpoint,
                "AZURE_OPENAI_API_KEY": settings.azure_api_key,
                "AZURE_OPENAI_DEPLOYMENT": settings.azure_deployment,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError(f"Missing Azure OpenAI settings in .env: {', '.join(missing)}")

        if settings.azure_api_version == "v1":
            # Azure's current "v1" API is OpenAI-compatible: the standard OpenAI client
            # talks to <endpoint>/openai/v1/ and `model` is the deployment name.
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                base_url=settings.azure_endpoint.rstrip("/") + "/openai/v1/",
                api_key=settings.azure_api_key,
                model=settings.azure_deployment,
                max_retries=3,
                timeout=120,
                callbacks=callbacks,
            )

        # Older dated API versions (e.g. "2024-10-21") use the Azure-specific client.
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=settings.azure_endpoint,
            api_key=settings.azure_api_key,
            azure_deployment=settings.azure_deployment,
            api_version=settings.azure_api_version,
            max_retries=3,
            timeout=120,
            callbacks=callbacks,
        )

    if not settings.anthropic_api_key:
        raise RuntimeError("Missing ANTHROPIC_API_KEY in .env")
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(
        model=settings.anthropic_model,
        api_key=settings.anthropic_api_key,
        max_tokens=16000,
        max_retries=3,
        timeout=300,
        callbacks=callbacks,
    )


def with_structured_output(model: BaseChatModel, schema):
    """Ask the model to answer with JSON that matches a Pydantic schema.

    `json_schema` uses each provider's native structured-output mode (the response
    is constrained to the schema), instead of the older "fake tool call" trick.
    """
    return model.with_structured_output(schema, method="json_schema")
