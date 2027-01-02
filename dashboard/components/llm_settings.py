"""Shared LLM settings component for the Portable Alpha dashboard.

This module provides UI-agnostic helpers that resolve provider, model, and
API-key configuration for the LLM-powered dashboard features (Explain,
Compare, Config Chat).  It is modelled after the Trend project's
``streamlit_app/components/llm_settings.py`` but adapted for Portable
Alpha's env-var conventions and the ``pa_core.llm`` provider interface.

Key responsibilities:

* Read secrets from ``st.secrets``, environment variables, or user input.
* Mask API keys so they never appear verbatim in the UI or logs.
* Resolve a ``LLMProviderConfig`` compatible with
  ``pa_core.llm.create_llm()``.

Environment variables
---------------------
PA_LLM_PROVIDER      – provider name: "openai" | "anthropic" | "azure_openai"
                       (default: "openai")
PA_LLM_MODEL         – model override (default: per-provider, see
                       ``pa_core.llm.provider``)
PA_LLM_BASE_URL      – optional custom endpoint URL
PA_LLM_API_VERSION   – Azure OpenAI API version when provider is azure_openai
PA_LLM_ORG           – optional organisation id
PA_STREAMLIT_API_KEY  – explicit API key for Streamlit dashboard use

Provider key lookup: OPENAI_API_KEY (openai), CLAUDE_API_STRANSKE
(anthropic). Azure uses the dashboard-specific or explicit key.
LANGSMITH_API_KEY and LANGCHAIN_API_KEY are reserved for independent tracing
configuration.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from pa_core.llm.provider import LLMProviderConfig, effective_model_name
from pa_core.llm.tracing import langsmith_tracing_configured

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment variable names
# ---------------------------------------------------------------------------

ENV_PROVIDER = "PA_LLM_PROVIDER"
ENV_MODEL = "PA_LLM_MODEL"
ENV_BASE_URL = "PA_LLM_BASE_URL"
ENV_API_VERSION = "PA_LLM_API_VERSION"
ENV_AZURE_OPENAI_API_VERSION = "AZURE_OPENAI_API_VERSION"
ENV_ORG = "PA_LLM_ORG"
ENV_STREAMLIT_API_KEY = "PA_STREAMLIT_API_KEY"

# Provider-specific fallback key env vars
_PROVIDER_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "CLAUDE_API_STRANSKE",
}

# LangSmith tracing keys (reserved for tracing; never valid model credentials)
ENV_LANGSMITH_API_KEY = "LANGSMITH_API_KEY"
ENV_LANGCHAIN_API_KEY = "LANGCHAIN_API_KEY"
_TRACING_ONLY_KEY_ENV: frozenset[str] = frozenset({ENV_LANGSMITH_API_KEY, ENV_LANGCHAIN_API_KEY})

# Minimum visible chars when masking a key
_MASK_VISIBLE = 4

# Regex for strings that look like env-var names (all-caps, underscores)
_ENV_VAR_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{2,}$")

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

DEFAULT_PROVIDER = "openai"
_PROVIDER_OPTIONS: tuple[str, ...] = ("openai", "anthropic", "azure_openai")


def default_provider() -> str:
    """Return provider from ``PA_LLM_PROVIDER`` with a safe default."""
    value = read_secret(ENV_PROVIDER)
    if not value:
        return DEFAULT_PROVIDER
    return value.strip().lower()


def default_model() -> str | None:
    """Return model from ``PA_LLM_MODEL`` when configured."""
    return read_secret(ENV_MODEL)


def default_base_url() -> str | None:
    """Return custom endpoint URL from ``PA_LLM_BASE_URL`` when configured."""
    return read_secret(ENV_BASE_URL)


def default_api_version() -> str | None:
    """Return Azure OpenAI API version from supported env vars when configured."""
    return read_secret(ENV_API_VERSION) or read_secret(ENV_AZURE_OPENAI_API_VERSION)


def default_org() -> str | None:
    """Return organization id from ``PA_LLM_ORG`` when configured."""
    return read_secret(ENV_ORG)


def default_streamlit_api_key() -> str | None:
    """Return explicit dashboard key from ``PA_STREAMLIT_API_KEY`` when set."""
    return read_secret(ENV_STREAMLIT_API_KEY)


# ---------------------------------------------------------------------------
# API key sanitisation
# ---------------------------------------------------------------------------


def sanitize_api_key(key: str | None) -> str:
    """Return a masked version of *key* safe for display.

    >>> sanitize_api_key("sk-abc123xyz")
    'sk-a***xyz'
    >>> sanitize_api_key("")
    '(not set)'
    >>> sanitize_api_key(None)
    '(not set)'
    """
    if not key or not key.strip():
        return "(not set)"
    key = key.strip()
    # Replace non-printable characters so display/log sinks cannot be
    # influenced by control bytes while still masking the key shape.
    key = "".join(ch if ch.isprintable() else "?" for ch in key)
    if len(key) <= _MASK_VISIBLE * 2:
        return "*" * len(key)
    return key[:_MASK_VISIBLE] + "***" + key[-3:]


# ---------------------------------------------------------------------------
# Secret reading
# ---------------------------------------------------------------------------


def read_secret(name: str) -> str | None:
    """Read a secret by *name* from ``st.secrets`` then the environment.

    Returns ``None`` when the secret cannot be found in either location.
    """
    # Try st.secrets first (only when Streamlit is importable and running)
    try:
        import streamlit as st  # optional import

        value = st.secrets.get(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    except Exception:
        pass

    value = os.environ.get(name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


# ---------------------------------------------------------------------------
# Resolve key input (raw key or env-var name)
# ---------------------------------------------------------------------------


def resolve_api_key_input(raw_input: str | None) -> str | None:
    """Resolve *raw_input* to an API key value.

    If *raw_input* looks like an environment variable name (all uppercase,
    underscores) it is treated as an env-var reference and resolved via
    :func:`read_secret`.  Otherwise it is returned as-is (the literal key).

    Tracing-only environment variables (``LANGSMITH_API_KEY`` and
    ``LANGCHAIN_API_KEY``) are never resolved as model credentials.

    Returns ``None`` when no value can be determined.
    """
    if not raw_input or not raw_input.strip():
        return None

    raw_input = raw_input.strip()

    # If it looks like an env-var name, resolve it
    if _ENV_VAR_PATTERN.match(raw_input):
        if raw_input in _TRACING_ONLY_KEY_ENV:
            return None
        return read_secret(raw_input)

    # Treat as a literal key
    return raw_input


# ---------------------------------------------------------------------------
# Default API key resolution
# ---------------------------------------------------------------------------


def default_api_key(provider: str | None = None) -> str | None:
    """Return the best available API key for *provider*.

    Checks, in order:

    1. ``PA_STREAMLIT_API_KEY``
    2. The provider-specific env var (``OPENAI_API_KEY`` for openai,
       ``CLAUDE_API_STRANSKE`` for anthropic).

    Returns ``None`` when no key is available.
    """
    # 1. Explicit streamlit key
    key = default_streamlit_api_key()
    if key:
        return key

    # 2. Provider-specific fallback
    provider = (provider or default_provider()).strip().lower()
    env_name = _PROVIDER_KEY_ENV.get(provider)
    if env_name:
        key = read_secret(env_name)
        if key:
            return key

    # Tracing credentials never authorize model-provider requests.
    return None


# ---------------------------------------------------------------------------
# Full provider config resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMProviderDestination:
    """Resolved request settings shared by provider configuration and the dashboard."""

    provider: str
    model: str | None
    base_url: str | None = field(repr=False)


@dataclass(frozen=True)
class LLMDisplayMetadata:
    """Provider destination details suitable for the dashboard notice."""

    provider: str
    model: str
    endpoint: str
    langsmith_tracing_configured: bool


def resolve_llm_destination(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> LLMProviderDestination:
    """Apply the dashboard's provider, model, and endpoint defaults."""
    return LLMProviderDestination(
        provider=(provider or default_provider()).strip().lower(),
        model=model or default_model(),
        base_url=base_url or default_base_url(),
    )


def _endpoint_origin(base_url: str) -> str:
    try:
        parts = urlsplit(base_url)
        host = parts.hostname
        port = parts.port
    except ValueError:
        return "Invalid endpoint URL"

    if parts.scheme not in {"http", "https"} or not host or "\\" in parts.netloc:
        return "Invalid endpoint URL"
    if any(char.isspace() or not char.isprintable() for char in host):
        return "Invalid endpoint URL"

    authority = f"[{host}]" if ":" in host else host
    if port is not None:
        authority = f"{authority}:{port}"
    return f"{parts.scheme}://{authority}"


def _langsmith_gateway_base_url() -> str | None:
    gateway = os.getenv("LANGSMITH_GATEWAY", "")
    if gateway.lower() in {"true", "1", "yes"}:
        return "https://gateway.smith.langchain.com"
    if gateway and gateway.lower() not in {"false", "0", "no"}:
        return gateway
    return None


def _provider_sdk_base_url(provider: str) -> str | None:
    # Match the provider wrappers' endpoint precedence without constructing a client.
    if provider == "openai":
        return (
            os.getenv("OPENAI_API_BASE")
            or _langsmith_gateway_base_url()
            or os.getenv("OPENAI_BASE_URL")
        )
    if provider == "anthropic":
        return (
            os.getenv("ANTHROPIC_API_URL")
            or os.getenv("ANTHROPIC_BASE_URL")
            or _langsmith_gateway_base_url()
        )
    return None


def build_llm_display_metadata(destination: LLMProviderDestination) -> LLMDisplayMetadata:
    """Build display metadata without resolving a provider key or starting tracing."""
    base_url = destination.base_url or _provider_sdk_base_url(destination.provider)

    if base_url:
        endpoint = _endpoint_origin(base_url)
    elif destination.provider == "azure_openai":
        endpoint = "Azure endpoint required"
    else:
        endpoint = "Provider SDK default endpoint"
    return LLMDisplayMetadata(
        provider=destination.provider,
        model=effective_model_name(destination.provider, destination.model),
        endpoint=endpoint,
        langsmith_tracing_configured=langsmith_tracing_configured(),
    )


def resolve_llm_provider_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    api_version: str | None = None,
    org: str | None = None,
) -> LLMProviderConfig:
    """Build a :class:`LLMProviderConfig` from explicit args + env defaults.

    Parameters
    ----------
    provider
        Provider name override.  Falls back to ``PA_LLM_PROVIDER`` then
        ``"openai"``.
    model
        Model name override.  Falls back to ``PA_LLM_MODEL`` (or
        provider default when ``None``).
    api_key
        Raw API key or env-var name.  Falls back to :func:`default_api_key`.
        Tracing-only env vars (``LANGSMITH_API_KEY``, ``LANGCHAIN_API_KEY``)
        are never resolved as model credentials.
    base_url
        Custom base URL override.  Falls back to ``PA_LLM_BASE_URL``. For
        ``azure_openai`` this becomes the required ``azure_endpoint`` credential.
    api_version
        Azure OpenAI API version override. Falls back to ``PA_LLM_API_VERSION``
        then ``AZURE_OPENAI_API_VERSION``.
    org
        Organisation id.  Falls back to ``PA_LLM_ORG``.

    Returns
    -------
    LLMProviderConfig
        Ready to pass to ``pa_core.llm.create_llm()``.

    Raises
    ------
    ValueError
        When no API key can be resolved.  The error message includes
        guidance on which env var to set but **never** includes the key
        value itself.
    """
    destination = resolve_llm_destination(provider=provider, model=model, base_url=base_url)
    resolved_provider = destination.provider

    # Key resolution: explicit → resolve input → default
    resolved_key = resolve_api_key_input(api_key) or default_api_key(resolved_provider)

    if not resolved_key:
        env_hint = _PROVIDER_KEY_ENV.get(resolved_provider, ENV_STREAMLIT_API_KEY)
        raise ValueError(
            f"No API key found for provider '{resolved_provider}'. "
            f"Set the {env_hint} environment variable or provide a key "
            f"in the dashboard settings."
        )

    resolved_base_url = destination.base_url
    resolved_api_version = api_version or default_api_version()
    resolved_org = org or default_org()

    client_kwargs: dict[str, Any] = {}
    if resolved_base_url and resolved_provider != "azure_openai":
        client_kwargs["base_url"] = resolved_base_url
    if resolved_org and resolved_provider in {"openai", "azure_openai"}:
        client_kwargs["organization"] = resolved_org
    elif resolved_org and resolved_provider == "anthropic":
        logger.info("Ignoring PA_LLM_ORG for Anthropic because organization is unsupported.")

    credentials: dict[str, str] = {"api_key": resolved_key}
    if resolved_provider == "azure_openai":
        missing_azure_fields: list[str] = []
        if not resolved_base_url:
            missing_azure_fields.append(f"base_url ({ENV_BASE_URL})")
        if not resolved_api_version:
            missing_azure_fields.append(
                f"api_version ({ENV_API_VERSION} or {ENV_AZURE_OPENAI_API_VERSION})"
            )
        if missing_azure_fields:
            if len(missing_azure_fields) == 1:
                missing_hint = missing_azure_fields[0]
            else:
                missing_hint = " and ".join(missing_azure_fields)
            raise ValueError(
                "Azure OpenAI settings are incomplete. Missing "
                + missing_hint
                + ". Set the matching environment variable or provide the missing "
                "dashboard setting."
            )
        credentials["azure_endpoint"] = resolved_base_url
        credentials["api_version"] = resolved_api_version

    return LLMProviderConfig(
        provider_name=resolved_provider,
        credentials=credentials,
        model_name=destination.model,
        client_kwargs=client_kwargs,
    )


# ---------------------------------------------------------------------------
# Shared Streamlit controls
# ---------------------------------------------------------------------------


def render_llm_destination_notice(
    *,
    provider: str,
    model: str | None = None,
    base_url: str | None = None,
    st_module: Any,
) -> None:
    """Show the effective destination and data-handling requirements before submission."""
    destination = resolve_llm_destination(provider=provider, model=model, base_url=base_url)
    metadata = build_llm_display_metadata(destination)
    tracing = "configured" if metadata.langsmith_tracing_configured else "not configured"
    st_module.warning(
        "This action can send data to the configured provider. Before submitting proprietary "
        "data, verify that the endpoint is authorized for no-train use and that redaction is "
        "configured."
    )
    # Render configured values as plain text so Markdown in a model or hostname is inert.
    st_module.text(
        f"Provider: {metadata.provider}\n"
        f"Model: {metadata.model}\n"
        f"Endpoint: {metadata.endpoint}\n"
        f"LangSmith tracing: {tracing}"
    )


def render_llm_settings_expander(
    *,
    key_prefix: str,
    include_azure_fields: bool = False,
    expanded: bool = False,
    st_module: Any | None = None,
) -> dict[str, str]:
    """Render provider-scoped LLM Settings widgets inside a Streamlit expander.

    Parameters
    ----------
    key_prefix
        Prefix used for session-state widget keys (e.g. ``"explain_results"``
        or ``"wizard_config_chat"``).
    include_azure_fields
        When ``True``, render Azure endpoint and API version inputs while
        ``azure_openai`` is selected.
    expanded
        Initial expanded state for the expander container.
    st_module
        Optional Streamlit module or test stub to render against.

    Returns
    -------
    dict[str, str]
        Selected ``provider``, ``model``, provider-scoped ``api_key_key``,
        and (when ``include_azure_fields`` and ``azure_openai`` are active)
        ``base_url`` and ``api_version``.
    """
    if st_module is None:
        import streamlit as st_ui
    else:
        st_ui = st_module

    provider_key = f"{key_prefix}_provider"
    api_key_base_key = f"{key_prefix}_api_key"
    model_key = f"{key_prefix}_model"
    base_url_key = f"{key_prefix}_base_url"
    api_version_key = f"{key_prefix}_api_version"

    provider_options = list(_PROVIDER_OPTIONS)
    base_url = ""
    api_version = ""

    with st_ui.expander("LLM Settings", expanded=expanded):
        provider_default = str(st_ui.session_state.get(provider_key, default_provider())).lower()
        if provider_default not in provider_options:
            provider_default = "openai"

        st_ui.selectbox(
            "Provider",
            provider_options,
            index=provider_options.index(provider_default),
            key=provider_key,
        )

        current_provider = str(st_ui.session_state.get(provider_key, provider_default)).lower()
        api_key_key = f"{api_key_base_key}::{current_provider}"
        # Legacy unscoped keys have no trustworthy provider binding.
        st_ui.session_state.pop(api_key_base_key, None)
        saved_key = f"{api_key_key}::saved"
        if api_key_key not in st_ui.session_state:
            st_ui.session_state[api_key_key] = st_ui.session_state.get(saved_key, "")
        override = st_ui.text_input(
            "API Key",
            value="",
            key=api_key_key,
            type="password",
            help="Enter a literal key or an environment variable name.",
        )
        # Streamlit removes unrendered widget keys; this key is not a widget.
        st_ui.session_state[saved_key] = override
        st_ui.text_input(
            "Model (optional)",
            value=st_ui.session_state.get(model_key, ""),
            key=model_key,
        )
        if include_azure_fields and current_provider == "azure_openai":
            base_url_saved_key = f"{base_url_key}::saved"
            api_version_saved_key = f"{api_version_key}::saved"
            if base_url_key not in st_ui.session_state:
                if base_url_saved_key in st_ui.session_state:
                    st_ui.session_state[base_url_key] = st_ui.session_state[base_url_saved_key]
                else:
                    st_ui.session_state[base_url_key] = default_base_url() or ""
            if api_version_key not in st_ui.session_state:
                if api_version_saved_key in st_ui.session_state:
                    st_ui.session_state[api_version_key] = st_ui.session_state[
                        api_version_saved_key
                    ]
                else:
                    st_ui.session_state[api_version_key] = default_api_version() or ""
            raw_base_url = st_ui.text_input(
                "Azure endpoint",
                value="",
                key=base_url_key,
            )
            raw_api_version = st_ui.text_input(
                "Azure API version",
                value="",
                key=api_version_key,
            )
            # Streamlit removes unrendered widget keys; these keys are not widgets.
            st_ui.session_state[base_url_saved_key] = raw_base_url
            st_ui.session_state[api_version_saved_key] = raw_api_version
            base_url = str(raw_base_url or "").strip()
            api_version = str(raw_api_version or "").strip()

    return {
        "provider": current_provider,
        "model": str(st_ui.session_state.get(model_key, "")).strip(),
        "api_key_key": api_key_key,
        "base_url": base_url,
        "api_version": api_version,
    }


__all__ = [
    "ENV_BASE_URL",
    "ENV_API_VERSION",
    "ENV_AZURE_OPENAI_API_VERSION",
    "ENV_LANGCHAIN_API_KEY",
    "ENV_LANGSMITH_API_KEY",
    "ENV_MODEL",
    "ENV_ORG",
    "ENV_PROVIDER",
    "ENV_STREAMLIT_API_KEY",
    "DEFAULT_PROVIDER",
    "LLMDisplayMetadata",
    "LLMProviderDestination",
    "build_llm_display_metadata",
    "default_api_key",
    "default_api_version",
    "default_base_url",
    "default_model",
    "default_org",
    "default_provider",
    "default_streamlit_api_key",
    "read_secret",
    "render_llm_destination_notice",
    "render_llm_settings_expander",
    "resolve_api_key_input",
    "resolve_llm_destination",
    "resolve_llm_provider_config",
    "sanitize_api_key",
]
