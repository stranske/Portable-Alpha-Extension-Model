"""Provider factory helpers for chat-model clients."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from pydantic import SecretStr

_REQUIRED_CREDENTIAL_KEYS: dict[str, tuple[str, ...]] = {
    "anthropic": ("api_key",),
    "azure_openai": ("api_key", "azure_endpoint", "api_version"),
    "openai": ("api_key",),
}

_DEFAULT_MODEL_NAMES: dict[str, str] = {
    "anthropic": "claude-sonnet-5-5",
    "azure_openai": "gpt-5.4-mini",
    "openai": "gpt-5.4-mini",
}

# Keep the existing Azure deployment alias for callers without an override.
_DEFAULT_AZURE_DEPLOYMENT_NAME = "gpt-4o-mini"  # model-pin: not-a-pin


ANTHROPIC_THINKING_MAX_TOKENS = 16000


def _is_claude5_family(model: str) -> bool:
    lowered = model.lower().strip()
    return any(
        lowered.startswith(f"claude-{family}-5") for family in ("opus", "sonnet", "haiku", "fable")
    )


@dataclass(frozen=True)
class LLMProviderConfig:
    """Configuration for building an LLM provider client."""

    provider_name: str
    credentials: Mapping[str, str]
    model_name: str | None = None
    client_kwargs: Mapping[str, Any] = field(default_factory=dict)


def _missing_credential_keys(config: LLMProviderConfig) -> list[str]:
    required = _REQUIRED_CREDENTIAL_KEYS.get(config.provider_name.strip().lower())
    if required is None:
        raise ValueError(f"Unsupported provider_name: {config.provider_name}")

    missing: list[str] = []
    for key in required:
        value = config.credentials.get(key)
        if not isinstance(value, str) or not value.strip():
            missing.append(key)
    return missing


def create_llm(config: LLMProviderConfig) -> Any:
    """Create and return a provider client instance from ``config``."""

    missing = _missing_credential_keys(config)
    if missing:
        missing_csv = ", ".join(missing)
        raise ValueError(
            f"Missing required credential keys for provider '{config.provider_name}': {missing_csv}"
        )

    provider_name = config.provider_name.strip().lower()
    model_name = config.model_name or _DEFAULT_MODEL_NAMES.get(provider_name, "gpt-5.4-mini")

    if provider_name == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=SecretStr(config.credentials["api_key"]),
            **dict(config.client_kwargs),
        )

    if provider_name == "anthropic":
        from langchain_anthropic import ChatAnthropic

        anthropic_kwargs = dict(config.client_kwargs)
        if _is_claude5_family(model_name):
            # Always-thinking family: thinking tokens count against max_tokens, and
            # langchain-anthropic falls back to 4096 for models it has no profile for.
            anthropic_kwargs.setdefault("max_tokens", ANTHROPIC_THINKING_MAX_TOKENS)
        return ChatAnthropic(
            model_name=model_name,
            api_key=SecretStr(config.credentials["api_key"]),
            **anthropic_kwargs,
        )

    if provider_name == "azure_openai":
        from langchain_openai import AzureChatOpenAI

        azure_kwargs = dict(config.client_kwargs)
        if not (
            config.model_name
            or azure_kwargs.get("azure_deployment")
            or azure_kwargs.get("deployment_name")
        ):
            # Without an explicit deployment, the SDK routes using the model field.
            model_name = _DEFAULT_AZURE_DEPLOYMENT_NAME
        return AzureChatOpenAI(
            model=model_name,
            api_key=SecretStr(config.credentials["api_key"]),
            azure_endpoint=config.credentials["azure_endpoint"],
            api_version=config.credentials["api_version"],
            **azure_kwargs,
        )

    raise ValueError(f"Unsupported provider_name: {config.provider_name}")
