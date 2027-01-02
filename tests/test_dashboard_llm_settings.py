"""Tests for dashboard.components.llm_settings."""

from __future__ import annotations

import ast
import os
import re
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

# ---------------------------------------------------------------------------
# Ensure project root importable
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from dashboard.components.llm_settings import (  # noqa: E402
    build_llm_display_metadata,
    default_api_key,
    default_api_version,
    default_base_url,
    default_model,
    default_org,
    default_provider,
    default_streamlit_api_key,
    read_secret,
    resolve_api_key_input,
    resolve_llm_destination,
    resolve_llm_provider_config,
    sanitize_api_key,
)

# Pattern that matches common API key prefixes – used to verify no secrets
# leak into captured output.
_SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9]{10,}|ghp_[A-Za-z0-9]{10,}")


def test_display_metadata_matches_provider_destination_without_network(socket_connect_guard):
    env = {
        "PA_LLM_PROVIDER": "  AnThRoPiC  ",
        "PA_LLM_MODEL": "ambient-model",
        "PA_LLM_BASE_URL": (
            "https://userinfo-marker:password-marker@ambient.example.invalid:8443"
            "/path-marker?query-marker#fragment-marker"
        ),
        "PA_STREAMLIT_API_KEY": "synthetic-key-marker",
        "PA_LLM_API_VERSION": "2025-01-01",
    }
    with (
        mock.patch.dict(sys.modules, {"streamlit": None}),
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch("pa_core.llm.provider.create_llm") as factory,
    ):
        for overrides, endpoint in (
            ({}, "https://ambient.example.invalid:8443"),
            (
                {
                    "provider": "azure_openai",
                    "model": "widget-model",
                    "base_url": "https://[2001:db8::1]/path-marker?query-marker#fragment-marker",
                },
                "https://[2001:db8::1]",
            ),
        ):
            destination = resolve_llm_destination(**overrides)
            metadata = build_llm_display_metadata(destination)
            config = resolve_llm_provider_config(**overrides)
            assert metadata.provider == config.provider_name
            assert metadata.model == config.model_name
            assert metadata.endpoint == endpoint
            request_url = (
                config.credentials["azure_endpoint"]
                if config.provider_name == "azure_openai"
                else config.client_kwargs["base_url"]
            )
            assert request_url == overrides.get("base_url", env["PA_LLM_BASE_URL"])
            assert "marker" not in repr(metadata)
            assert "marker" not in repr(destination)
        factory.assert_not_called()
        assert dict(os.environ) == env
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    "endpoint_env,expected_host",
    [
        ({"OPENAI_BASE_URL": "https://sdk.example.invalid/synthetic-path"}, "sdk.example.invalid"),
        (
            {
                "OPENAI_API_BASE": "https://langchain.example.invalid/synthetic-path",
                "OPENAI_BASE_URL": "https://sdk.example.invalid",
                "LANGSMITH_GATEWAY": "true",
            },
            "langchain.example.invalid",
        ),
        (
            {"LANGSMITH_GATEWAY": "true", "OPENAI_BASE_URL": "https://sdk.example.invalid"},
            "gateway.smith.langchain.com",
        ),
        (
            {"LANGSMITH_GATEWAY": "https://gateway.example.invalid/synthetic-path"},
            "gateway.example.invalid",
        ),
        (
            {"LANGSMITH_GATEWAY": "false", "OPENAI_BASE_URL": "https://sdk.example.invalid"},
            "sdk.example.invalid",
        ),
        (
            {
                "PA_LLM_BASE_URL": "https://dashboard.example.invalid/synthetic-path",
                "OPENAI_API_BASE": "https://langchain.example.invalid",
                "OPENAI_BASE_URL": "https://sdk.example.invalid",
                "LANGSMITH_GATEWAY": "true",
            },
            "dashboard.example.invalid",
        ),
    ],
)
def test_openai_display_endpoint_matches_offline_sdk(
    endpoint_env, expected_host, socket_connect_guard
):
    pytest.importorskip("langchain_openai")
    from pa_core.llm.provider import create_llm

    env = {"OPENAI_API_KEY": "synthetic-provider", **endpoint_env}
    with (
        mock.patch.dict(sys.modules, {"streamlit": None}),
        mock.patch.dict(os.environ, env, clear=True),
    ):
        metadata = build_llm_display_metadata(resolve_llm_destination(provider="openai"))
        assert dict(os.environ) == env
        client = create_llm(resolve_llm_provider_config(provider="openai"))
        assert client.root_client.base_url.host == expected_host
        assert metadata.endpoint == f"https://{expected_host}"
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    "endpoint_env,expected_endpoint",
    [
        (
            {"ANTHROPIC_BASE_URL": "https://sdk.example.invalid/synthetic-path"},
            "https://sdk.example.invalid",
        ),
        (
            {
                "ANTHROPIC_API_URL": (
                    "https://synthetic-user@langchain.example.invalid:8443/synthetic-path"
                    "?q=synthetic-query#synthetic-fragment"
                ),
                "ANTHROPIC_BASE_URL": "https://sdk.example.invalid",
                "LANGSMITH_GATEWAY": "true",
            },
            "https://langchain.example.invalid:8443",
        ),
        (
            {"LANGSMITH_GATEWAY": "true"},
            "https://gateway.smith.langchain.com",
        ),
        (
            {"LANGSMITH_GATEWAY": "https://gateway.example.invalid/synthetic-path"},
            "https://gateway.example.invalid",
        ),
        (
            {
                "PA_LLM_BASE_URL": "https://dashboard.example.invalid/synthetic-path",
                "ANTHROPIC_API_URL": "https://langchain.example.invalid",
                "LANGSMITH_GATEWAY": "true",
            },
            "https://dashboard.example.invalid",
        ),
        ({"LANGSMITH_GATEWAY": "false"}, "Provider SDK default endpoint"),
    ],
)
def test_anthropic_display_endpoint_uses_sdk_precedence(
    endpoint_env, expected_endpoint, socket_connect_guard
):
    with (
        mock.patch.dict(sys.modules, {"streamlit": None}),
        mock.patch.dict(os.environ, endpoint_env, clear=True),
        mock.patch("pa_core.llm.provider.create_llm") as factory,
    ):
        metadata = build_llm_display_metadata(resolve_llm_destination(provider="anthropic"))
        assert metadata.endpoint == expected_endpoint
        assert dict(os.environ) == endpoint_env
        factory.assert_not_called()
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    "tracing_env,expected",
    [
        ({}, False),
        ({"LANGCHAIN_TRACING_V2": "true", "LANGCHAIN_API_KEY": "synthetic-legacy"}, True),
        ({"LANGSMITH_TRACING_V2": "true"}, True),
        ({"LANGCHAIN_TRACING": "true"}, True),
        ({"LANGSMITH_TRACING_V2": "false", "LANGCHAIN_TRACING_V2": "true"}, False),
        ({"LANGSMITH_API_KEY": "  "}, False),
        ({"LANGSMITH_API_KEY": "synthetic-tracing"}, True),
        ({"LANGSMITH_API_KEY": "synthetic-tracing", "LANGCHAIN_TRACING_V2": "false"}, False),
        (
            {
                "LANGSMITH_API_KEY": "synthetic-tracing",
                "LANGSMITH_TRACING": "false",
                "LANGCHAIN_TRACING_V2": "true",
            },
            True,
        ),
        (
            {
                "LANGSMITH_API_KEY": "synthetic-tracing",
                "LANGSMITH_TRACING": " 1 ",
                "LANGCHAIN_TRACING_V2": "false",
            },
            True,
        ),
    ],
)
def test_display_metadata_reads_tracing_configuration(tracing_env, expected, socket_connect_guard):
    env = {"OPENAI_API_KEY": "synthetic-provider", **tracing_env}
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch("pa_core.llm.tracing._LANGSMITH_ENABLED", not expected),
        mock.patch.object(os, "putenv", wraps=os.putenv) as putenv,
        mock.patch.object(os, "unsetenv", wraps=os.unsetenv) as unsetenv,
    ):
        destination = resolve_llm_destination(
            provider="openai", model="example-model", base_url="https://example.invalid"
        )
        metadata = build_llm_display_metadata(destination)
        assert metadata.langsmith_tracing_configured is expected
        putenv.assert_not_called()
        unsetenv.assert_not_called()
        assert dict(os.environ) == env
        assert "synthetic-" not in repr(metadata)
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    "base_url,expected",
    [
        (None, "Azure endpoint required"),
        ("userinfo-marker@relative/path-marker", "Invalid endpoint URL"),
        ("https://[path-marker]?query-marker", "Invalid endpoint URL"),
        ("https://example.invalid:query-marker", "Invalid endpoint URL"),
    ],
)
def test_display_metadata_for_incomplete_azure_settings(base_url, expected):
    with (
        mock.patch.dict(sys.modules, {"streamlit": None}),
        mock.patch.dict(os.environ, {}, clear=True),
    ):
        destination = resolve_llm_destination(provider="azure_openai", base_url=base_url)
        metadata = build_llm_display_metadata(destination)
    assert metadata.provider == "azure_openai"
    assert metadata.model == "gpt-5.4-mini"
    assert metadata.endpoint == expected


# ===================================================================
# env default readers
# ===================================================================


class TestEnvDefaultReaders:
    """Verify PA_* env var defaults are read with safe fallback behavior."""

    def _clean_env(self) -> dict[str, str]:
        remove = {
            "PA_LLM_PROVIDER",
            "PA_LLM_MODEL",
            "PA_LLM_BASE_URL",
            "PA_LLM_API_VERSION",
            "AZURE_OPENAI_API_VERSION",
            "PA_LLM_ORG",
            "PA_STREAMLIT_API_KEY",
        }
        return {k: v for k, v in os.environ.items() if k not in remove}

    def test_provider_default_openai_when_unset(self) -> None:
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            assert default_provider() == "openai"

    def test_provider_from_env(self) -> None:
        env = {**self._clean_env(), "PA_LLM_PROVIDER": "Anthropic"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_provider() == "anthropic"

    def test_model_from_env(self) -> None:
        env = {**self._clean_env(), "PA_LLM_MODEL": "gpt-4o-mini"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_model() == "gpt-4o-mini"

    def test_base_url_from_env(self) -> None:
        env = {**self._clean_env(), "PA_LLM_BASE_URL": "https://example.test"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_base_url() == "https://example.test"

    def test_api_version_from_portable_env(self) -> None:
        env = {**self._clean_env(), "PA_LLM_API_VERSION": "2024-10-21"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_api_version() == "2024-10-21"

    def test_api_version_falls_back_to_azure_env(self) -> None:
        env = {**self._clean_env(), "AZURE_OPENAI_API_VERSION": "2024-08-01-preview"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_api_version() == "2024-08-01-preview"

    def test_org_from_env(self) -> None:
        env = {**self._clean_env(), "PA_LLM_ORG": "org-abc"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_org() == "org-abc"

    def test_streamlit_key_from_env(self) -> None:
        env = {**self._clean_env(), "PA_STREAMLIT_API_KEY": "streamlit-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_streamlit_api_key() == "streamlit-key"


# ===================================================================
# sanitize_api_key
# ===================================================================


class TestSanitizeApiKey:
    """Verify keys are masked so they never appear verbatim."""

    def test_none(self) -> None:
        assert sanitize_api_key(None) == "(not set)"

    def test_empty(self) -> None:
        assert sanitize_api_key("") == "(not set)"

    def test_whitespace_only(self) -> None:
        assert sanitize_api_key("   ") == "(not set)"

    def test_short_key_fully_masked(self) -> None:
        result = sanitize_api_key("abcd1234")
        assert "*" in result
        # Full key should NOT appear
        assert "abcd1234" not in result

    def test_long_key_partial_reveal(self) -> None:
        key = "sk-abc123xyz7890longkey"
        result = sanitize_api_key(key)
        # First 4 chars visible, last 3 visible, stars in middle
        assert result.startswith("sk-a")
        assert result.endswith("key")
        assert "***" in result
        # Full key never appears
        assert key not in result

    def test_key_not_in_output(self) -> None:
        """No complete key value should survive sanitisation."""
        key = "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz"
        result = sanitize_api_key(key)
        assert key not in result

    def test_special_characters_are_masked_without_leak(self) -> None:
        key = "  sk-!@#$_+[]{}()|:;,./?<>  "
        result = sanitize_api_key(key)
        assert result.startswith("sk-!")
        assert result.endswith("<>")
        assert "***" in result
        assert key.strip() not in result

    @pytest.mark.parametrize(
        "key,expected_prefix,expected_suffix",
        [
            ("++++----====????", "++++", "???"),
            ("ABCD!@#$%^&*()_+", "ABCD", ")_+"),
            ("path/with\\slashes<>", "path", "<>"),
        ],
    )
    def test_special_character_keys_preserve_only_safe_edges(
        self, key: str, expected_prefix: str, expected_suffix: str
    ) -> None:
        result = sanitize_api_key(key)
        assert result.startswith(expected_prefix)
        assert result.endswith(expected_suffix)
        assert "***" in result
        assert key not in result

    def test_internal_whitespace_and_control_chars_do_not_bypass_masking(self) -> None:
        key = "\t sk-\nabc\rdef\x0bghi \n"
        result = sanitize_api_key(key)
        assert result.startswith("sk-?")
        assert result.endswith("ghi")
        assert "***" in result
        assert key.strip() not in result
        assert all(ch.isprintable() for ch in result)

    def test_ansi_escape_sequence_is_sanitized_to_printable_masked_output(self) -> None:
        key = "sk-\x1b[31mred\x1b[0m-key"
        result = sanitize_api_key(key)
        assert "***" in result
        assert "\x1b" not in result
        assert all(ch.isprintable() for ch in result)

    def test_null_and_del_control_chars_are_sanitized_before_masking(self) -> None:
        key = "sk-\x00abc\x7fxyz9"
        result = sanitize_api_key(key)
        assert result == "sk-?***yz9"
        assert "\x00" not in result
        assert "\x7f" not in result
        assert all(ch.isprintable() for ch in result)

    @pytest.mark.parametrize("key", ["abcdefgh", "abcd1234"])
    def test_boundary_length_fully_masked(self, key: str) -> None:
        assert sanitize_api_key(key) == "*" * len(key)

    def test_boundary_nine_characters_masks_middle_only(self) -> None:
        key = "abcd12345"
        result = sanitize_api_key(key)
        assert result == "abcd***345"

    def test_boundary_nine_characters_with_special_chars_masks_middle_only(self) -> None:
        key = "AB$%123?!"
        result = sanitize_api_key(key)
        assert result == "AB$%***3?!"

    def test_surrounding_whitespace_is_trimmed_before_masking(self) -> None:
        key = "  sk-abc123xyz  "
        result = sanitize_api_key(key)
        assert result == "sk-a***xyz"
        assert key not in result

    @pytest.mark.parametrize("key", ["!", "[]", "@#$", "a b"])
    def test_very_short_special_keys_are_fully_masked(self, key: str) -> None:
        result = sanitize_api_key(key)
        assert result == "*" * len(key)
        assert key not in result


# ===================================================================
# read_secret
# ===================================================================


class TestReadSecret:
    """Test st.secrets + environment resolution order."""

    def test_prefers_streamlit_secrets(self) -> None:
        fake_streamlit = types.SimpleNamespace(secrets={"OPENAI_API_KEY": "from-secrets"})
        with mock.patch.dict(sys.modules, {"streamlit": fake_streamlit}):
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "from-env"}, clear=True):
                assert read_secret("OPENAI_API_KEY") == "from-secrets"

    def test_falls_back_to_environment(self) -> None:
        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "from-env"}, clear=True):
                assert read_secret("OPENAI_API_KEY") == "from-env"

    def test_returns_none_for_missing_or_blank(self) -> None:
        fake_streamlit = types.SimpleNamespace(secrets={"OPENAI_API_KEY": "   "})
        with mock.patch.dict(sys.modules, {"streamlit": fake_streamlit}):
            with mock.patch.dict(os.environ, {"OPENAI_API_KEY": " "}, clear=True):
                assert read_secret("OPENAI_API_KEY") is None


# ===================================================================
# resolve_api_key_input
# ===================================================================


class TestResolveApiKeyInput:
    """Test direct key vs env-var name resolution."""

    def test_none(self) -> None:
        assert resolve_api_key_input(None) is None

    def test_empty(self) -> None:
        assert resolve_api_key_input("") is None

    def test_literal_key(self) -> None:
        # A value that does NOT look like an env-var name
        assert resolve_api_key_input("sk-abc123") == "sk-abc123"

    def test_env_var_name_resolves(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "resolved-value"}):
            assert resolve_api_key_input("OPENAI_API_KEY") == "resolved-value"

    def test_env_var_name_with_digits_and_underscores_resolves(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI2_API_KEY_V1": "resolved-v2"}):
            assert resolve_api_key_input("OPENAI2_API_KEY_V1") == "resolved-v2"

    def test_env_var_name_with_outer_whitespace_resolves(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "resolved-value"}):
            assert resolve_api_key_input("  OPENAI_API_KEY  ") == "resolved-value"

    def test_shortest_valid_env_var_name_resolves(self) -> None:
        with mock.patch.dict(os.environ, {"ABC": "resolved-abc"}):
            assert resolve_api_key_input("ABC") == "resolved-abc"

    def test_env_var_name_missing(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            # Patch st.secrets away
            with mock.patch.dict("sys.modules", {"streamlit": None}):
                assert resolve_api_key_input("MISSING_VAR") is None

    def test_strips_whitespace(self) -> None:
        assert resolve_api_key_input("  sk-abc123  ") == "sk-abc123"

    @pytest.mark.parametrize(
        "raw_input",
        [
            "openai_api_key",  # lowercase should not be treated as env var
            "OPENAI-API-KEY",  # disallowed character
            "AB",  # too short for env-var pattern
            "1OPENAI_API_KEY",  # must start with uppercase letter
            "_OPENAI_API_KEY",  # leading underscore is invalid
        ],
    )
    def test_invalid_env_var_formats_are_treated_as_literals(self, raw_input: str) -> None:
        assert resolve_api_key_input(raw_input) == raw_input

    def test_mixed_case_env_var_name_is_treated_as_literal(self) -> None:
        with mock.patch.dict(os.environ, {"OpenAI_API_KEY": "resolved-value"}, clear=True):
            assert resolve_api_key_input("OpenAI_API_KEY") == "OpenAI_API_KEY"

    def test_invalid_env_var_like_input_does_not_resolve_when_valid_var_exists(self) -> None:
        with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "resolved-value"}, clear=True):
            assert resolve_api_key_input("OPENAI-API-KEY") == "OPENAI-API-KEY"

    def test_tracing_env_var_names_excluded_before_and_after_tracing_setup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import pa_core.llm.tracing as tracing

        marker = "synthetic-tracing-marker-2697"
        names = (
            "LANGSMITH_API_KEY",
            "  LANGSMITH_API_KEY  ",
            "\tLANGSMITH_API_KEY\n",
            "LANGCHAIN_API_KEY",
            "  LANGCHAIN_API_KEY  ",
            "\n LANGCHAIN_API_KEY \t",
        )
        monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)

        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with mock.patch.dict(os.environ, {"LANGSMITH_API_KEY": marker}, clear=True):
                assert "LANGCHAIN_API_KEY" not in os.environ
                for raw_name in names:
                    assert resolve_api_key_input(raw_name) is None

                assert tracing.maybe_enable_langsmith_tracing() is True
                assert os.environ["LANGCHAIN_API_KEY"] == marker

                for raw_name in names:
                    assert resolve_api_key_input(raw_name) is None

    @pytest.mark.parametrize(
        "env",
        [
            {"LANGCHAIN_API_KEY": "synthetic-preexisting-langchain-2697"},
            {
                "LANGSMITH_API_KEY": "synthetic-langsmith-2697",
                "LANGCHAIN_API_KEY": "synthetic-preexisting-langchain-2697",
            },
        ],
    )
    def test_preexisting_langchain_api_key_excluded_with_and_without_whitespace(
        self, env: dict[str, str]
    ) -> None:
        names = (
            "LANGSMITH_API_KEY",
            "  LANGSMITH_API_KEY  ",
            "LANGCHAIN_API_KEY",
            "  LANGCHAIN_API_KEY  ",
        )
        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with mock.patch.dict(os.environ, env, clear=True):
                for raw_name in names:
                    assert resolve_api_key_input(raw_name) is None

    def test_tracing_env_var_names_excluded_when_present_in_streamlit_secrets(self) -> None:
        fake_streamlit = types.SimpleNamespace(
            secrets={
                "LANGSMITH_API_KEY": "synthetic-secrets-langsmith-2697",
                "LANGCHAIN_API_KEY": "synthetic-secrets-langchain-2697",
            }
        )
        with mock.patch.dict(sys.modules, {"streamlit": fake_streamlit}):
            with mock.patch.dict(os.environ, {}, clear=True):
                for raw_name in (
                    "LANGSMITH_API_KEY",
                    "  LANGSMITH_API_KEY  ",
                    "LANGCHAIN_API_KEY",
                    "  LANGCHAIN_API_KEY  ",
                ):
                    assert resolve_api_key_input(raw_name) is None

    def test_tracing_env_var_names_refused_before_secret_lookup(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dashboard.components import llm_settings

        looked_up: list[str] = []

        def spy_read_secret(name: str) -> str | None:
            looked_up.append(name)
            return f"unexpected-{name}"

        monkeypatch.setattr(llm_settings, "read_secret", spy_read_secret)
        for raw_name in (
            "LANGSMITH_API_KEY",
            "  LANGSMITH_API_KEY  ",
            "\tLANGSMITH_API_KEY\n",
            "LANGCHAIN_API_KEY",
            "  LANGCHAIN_API_KEY  ",
            "\n LANGCHAIN_API_KEY \t",
        ):
            assert resolve_api_key_input(raw_name) is None
        assert looked_up == []

    def test_valid_env_refs_and_literals_still_resolve_when_tracing_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import pa_core.llm.tracing as tracing

        monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
        env = {
            "LANGSMITH_API_KEY": "synthetic-tracing-marker-2697",
            "OPENAI_API_KEY": "synthetic-openai-valid",
            "CLAUDE_API_STRANSKE": "synthetic-anthropic-valid",
            "PA_STREAMLIT_API_KEY": "synthetic-streamlit-valid",
        }
        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with mock.patch.dict(os.environ, env, clear=True):
                assert tracing.maybe_enable_langsmith_tracing() is True
                assert resolve_api_key_input("LANGSMITH_API_KEY") is None
                assert resolve_api_key_input("LANGCHAIN_API_KEY") is None
                assert resolve_api_key_input("OPENAI_API_KEY") == "synthetic-openai-valid"
                assert resolve_api_key_input("  CLAUDE_API_STRANSKE  ") == (
                    "synthetic-anthropic-valid"
                )
                assert resolve_api_key_input("PA_STREAMLIT_API_KEY") == "synthetic-streamlit-valid"
                assert resolve_api_key_input("  sk-literal-override  ") == "sk-literal-override"


# ===================================================================
# default_api_key
# ===================================================================


class TestDefaultApiKey:
    """Test fallback chain for key resolution."""

    def _clean_env(self) -> dict[str, str]:
        """Return env dict with all LLM key vars removed."""
        remove = {
            "PA_STREAMLIT_API_KEY",
            "OPENAI_API_KEY",
            "CLAUDE_API_STRANSKE",
            "LANGSMITH_API_KEY",
            "LANGCHAIN_API_KEY",
        }
        return {k: v for k, v in os.environ.items() if k not in remove}

    def test_explicit_streamlit_key(self) -> None:
        env = {**self._clean_env(), "PA_STREAMLIT_API_KEY": "streamlit-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_api_key("openai") == "streamlit-key"

    def test_openai_fallback(self) -> None:
        env = {**self._clean_env(), "OPENAI_API_KEY": "openai-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_api_key("openai") == "openai-key"

    def test_anthropic_fallback(self) -> None:
        env = {**self._clean_env(), "CLAUDE_API_STRANSKE": "claude-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_api_key("anthropic") == "claude-key"

    @pytest.mark.parametrize("provider", ["openai", "anthropic", "azure_openai"])
    @pytest.mark.parametrize(
        "tracing_env",
        [
            {"LANGSMITH_API_KEY": "synthetic-tracing"},
            {"LANGCHAIN_API_KEY": "synthetic-langchain-tracing"},
            {
                "LANGSMITH_API_KEY": "synthetic-tracing",
                "LANGCHAIN_API_KEY": "synthetic-langchain-tracing",
            },
        ],
    )
    def test_langsmith_is_never_a_provider_credential(
        self, provider: str, tracing_env: dict[str, str]
    ) -> None:
        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with mock.patch.dict(os.environ, tracing_env, clear=True):
                assert default_api_key(provider) is None

    def test_no_key_returns_none(self) -> None:
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            assert default_api_key("openai") is None

    def test_streamlit_key_preferred_over_provider(self) -> None:
        env = {
            **self._clean_env(),
            "PA_STREAMLIT_API_KEY": "preferred",
            "OPENAI_API_KEY": "fallback",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_api_key("openai") == "preferred"

    def test_none_provider_defaults_to_openai(self) -> None:
        env = {**self._clean_env(), "OPENAI_API_KEY": "openai-key"}
        with mock.patch.dict(os.environ, env, clear=True):
            assert default_api_key(None) == "openai-key"


# ===================================================================
# resolve_llm_provider_config
# ===================================================================


class TestResolveLlmProviderConfig:
    """Test full provider config resolution."""

    def _clean_env(self) -> dict[str, str]:
        remove = {
            "PA_LLM_PROVIDER",
            "PA_LLM_MODEL",
            "PA_LLM_BASE_URL",
            "PA_LLM_API_VERSION",
            "AZURE_OPENAI_API_VERSION",
            "PA_LLM_ORG",
            "PA_STREAMLIT_API_KEY",
            "OPENAI_API_KEY",
            "CLAUDE_API_STRANSKE",
            "LANGSMITH_API_KEY",
            "LANGCHAIN_API_KEY",
        }
        return {k: v for k, v in os.environ.items() if k not in remove}

    def test_explicit_args(self) -> None:
        config = resolve_llm_provider_config(
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            api_key="test-key",
        )
        assert config.provider_name == "anthropic"
        assert config.model_name == "claude-sonnet-4-20250514"
        assert config.credentials["api_key"] == "test-key"

    def test_env_defaults(self) -> None:
        env = {
            **self._clean_env(),
            "PA_LLM_PROVIDER": "anthropic",
            "PA_LLM_MODEL": "claude-haiku",
            "CLAUDE_API_STRANSKE": "env-key",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = resolve_llm_provider_config()
            assert config.provider_name == "anthropic"
            assert config.model_name == "claude-haiku"
            assert config.credentials["api_key"] == "env-key"

    def test_missing_key_raises(self) -> None:
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            with pytest.raises(ValueError, match="No API key found"):
                resolve_llm_provider_config(provider="openai")

    def test_error_message_no_secrets(self) -> None:
        """Error message must NOT contain any key values."""
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            with pytest.raises(ValueError) as exc_info:
                resolve_llm_provider_config(provider="openai")
            msg = str(exc_info.value)
            assert "OPENAI_API_KEY" in msg  # env-var hint present
            assert not _SECRET_PATTERN.search(msg)

    def test_base_url_and_org(self) -> None:
        config = resolve_llm_provider_config(
            provider="openai",
            api_key="test-key",
            base_url="https://custom.api.com",
            org="org-123",
        )
        assert config.client_kwargs["base_url"] == "https://custom.api.com"
        assert config.client_kwargs["organization"] == "org-123"

    def test_anthropic_ignores_organization_and_retains_custom_base_url(self, caplog) -> None:
        with caplog.at_level("INFO", logger="dashboard.components.llm_settings"):
            config = resolve_llm_provider_config(
                provider="anthropic",
                api_key="anthropic-key",
                base_url="https://anthropic.example.test",
                org="org-not-for-anthropic",
            )

        assert config.client_kwargs == {"base_url": "https://anthropic.example.test"}
        assert "PA_LLM_ORG" in caplog.text
        assert "org-not-for-anthropic" not in caplog.text

    def test_azure_openai_config_populates_required_provider_credentials(self) -> None:
        config = resolve_llm_provider_config(
            provider="azure_openai",
            model="gpt-4o-mini",
            api_key="azure-key",
            base_url="https://portable-alpha.openai.azure.com",
            api_version="2024-10-21",
            org="org-azure",
        )

        assert config.provider_name == "azure_openai"
        assert config.credentials == {
            "api_key": "azure-key",
            "azure_endpoint": "https://portable-alpha.openai.azure.com",
            "api_version": "2024-10-21",
        }
        assert "base_url" not in config.client_kwargs
        assert config.client_kwargs["organization"] == "org-azure"

    def test_azure_openai_missing_endpoint_raises_without_secret_leak(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            resolve_llm_provider_config(
                provider="azure_openai",
                api_key="sk-secret-value-1234567890",
                api_version="2024-10-21",
            )

        message = str(exc_info.value)
        assert "PA_LLM_BASE_URL" in message
        assert "api_version" not in message
        assert "sk-secret-value-1234567890" not in message

    def test_azure_openai_missing_api_version_raises_without_secret_leak(self) -> None:
        with pytest.raises(ValueError) as exc_info:
            resolve_llm_provider_config(
                provider="azure_openai",
                api_key="sk-secret-value-1234567890",
                base_url="https://portable-alpha.openai.azure.com",
            )

        message = str(exc_info.value)
        assert "PA_LLM_API_VERSION" in message
        assert "AZURE_OPENAI_API_VERSION" in message
        assert "base_url" not in message
        assert "sk-secret-value-1234567890" not in message

    def test_default_provider_is_openai(self) -> None:
        env = {**self._clean_env(), "OPENAI_API_KEY": "key"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = resolve_llm_provider_config()
            assert config.provider_name == "openai"

    def test_env_var_as_api_key_input(self) -> None:
        env = {**self._clean_env(), "OPENAI_API_KEY": "resolved-via-env"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = resolve_llm_provider_config(
                provider="openai",
                api_key="OPENAI_API_KEY",
            )
            assert config.credentials["api_key"] == "resolved-via-env"

    def test_explicit_api_key_input_takes_precedence_over_default_chain(self) -> None:
        env = {
            **self._clean_env(),
            "PA_STREAMLIT_API_KEY": "streamlit-default",
            "OPENAI_API_KEY": "provider-default",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            config = resolve_llm_provider_config(
                provider="openai",
                api_key="sk-explicit-key",
            )
            assert config.credentials["api_key"] == "sk-explicit-key"

    def test_missing_env_var_reference_falls_back_to_default_key(self) -> None:
        env = {**self._clean_env(), "OPENAI_API_KEY": "provider-default"}
        with mock.patch.dict(os.environ, env, clear=True):
            config = resolve_llm_provider_config(
                provider="openai",
                api_key="MISSING_ENV_API_KEY",
            )
            assert config.credentials["api_key"] == "provider-default"

    def test_unset_env_vars_no_exception(self) -> None:
        """Importing and resolving with a key must not raise even when
        PA_LLM_PROVIDER, PA_LLM_MODEL, etc. are unset."""
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            config = resolve_llm_provider_config(api_key="fallback-key")
            assert config.provider_name == "openai"
            assert config.credentials["api_key"] == "fallback-key"

    @pytest.mark.parametrize("provider", ["openai", "anthropic", "azure_openai"])
    @pytest.mark.parametrize(
        "api_key_input",
        [
            None,
            "LANGSMITH_API_KEY",
            "  LANGSMITH_API_KEY  ",
            "LANGCHAIN_API_KEY",
            "  LANGCHAIN_API_KEY  ",
        ],
    )
    @pytest.mark.parametrize(
        "env_mode",
        [
            "before_tracing_setup",
            "after_tracing_setup",
            "preexisting_langchain",
            "both_preexisting",
            "both_with_tracing_setup",
        ],
    )
    def test_tracing_var_references_rejected_for_all_providers(
        self,
        monkeypatch: pytest.MonkeyPatch,
        socket_connect_guard,
        provider: str,
        api_key_input: str | None,
        env_mode: str,
    ) -> None:
        import pa_core.llm.tracing as tracing

        monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
        langsmith_marker = "synthetic-langsmith-marker-2697"
        langchain_marker = "synthetic-langchain-marker-2697"

        env: dict[str, str] = {}
        if provider == "azure_openai":
            env["PA_LLM_BASE_URL"] = "https://configured-azure.example.invalid"
            env["PA_LLM_API_VERSION"] = "2025-01-01"
        if env_mode in {"before_tracing_setup", "after_tracing_setup"}:
            env["LANGSMITH_API_KEY"] = langsmith_marker
        elif env_mode == "preexisting_langchain":
            env["LANGCHAIN_API_KEY"] = langchain_marker
        else:
            env["LANGSMITH_API_KEY"] = langsmith_marker
            env["LANGCHAIN_API_KEY"] = langchain_marker

        kwargs: dict[str, object] = {"provider": provider, "api_key": api_key_input}
        if provider == "azure_openai":
            kwargs["base_url"] = "https://configured-azure.example.invalid"
            kwargs["api_version"] = "2025-01-01"

        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with mock.patch.dict(os.environ, env, clear=True):
                if env_mode == "after_tracing_setup":
                    assert tracing.maybe_enable_langsmith_tracing() is True
                    assert os.environ["LANGCHAIN_API_KEY"] == langsmith_marker
                elif env_mode == "both_with_tracing_setup":
                    assert tracing.maybe_enable_langsmith_tracing() is True
                    assert os.environ["LANGCHAIN_API_KEY"] == langchain_marker

                with pytest.raises(ValueError, match="No API key found") as exc_info:
                    resolve_llm_provider_config(**kwargs)

        message = str(exc_info.value)
        assert langsmith_marker not in message
        assert langchain_marker not in message
        assert socket_connect_guard[0] == []

    @pytest.mark.parametrize(
        "provider,extra_env",
        [
            ("openai", {"PA_LLM_BASE_URL": "https://custom-openai.example.invalid"}),
            ("anthropic", {"PA_LLM_BASE_URL": "https://custom-anthropic.example.invalid"}),
            (
                "azure_openai",
                {
                    "PA_LLM_BASE_URL": "https://configured-azure.example.invalid",
                    "AZURE_OPENAI_API_VERSION": "2025-01-01",
                },
            ),
        ],
    )
    @pytest.mark.parametrize(
        "api_key_input",
        [
            None,
            "LANGSMITH_API_KEY",
            "  LANGSMITH_API_KEY  ",
            "LANGCHAIN_API_KEY",
            "  LANGCHAIN_API_KEY  ",
        ],
    )
    def test_env_configured_endpoints_reject_tracing_vars_in_env_and_secrets(
        self,
        monkeypatch: pytest.MonkeyPatch,
        socket_connect_guard,
        provider: str,
        extra_env: dict[str, str],
        api_key_input: str | None,
    ) -> None:
        import pa_core.llm.tracing as tracing

        monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
        langsmith_marker = "synthetic-endpoint-langsmith-2697"
        langchain_marker = "synthetic-endpoint-langchain-2697"

        env = {
            "PA_LLM_PROVIDER": provider,
            "LANGSMITH_API_KEY": langsmith_marker,
            "LANGCHAIN_API_KEY": langchain_marker,
            **extra_env,
        }
        fake_streamlit = types.SimpleNamespace(
            secrets={
                "LANGSMITH_API_KEY": langsmith_marker,
                "LANGCHAIN_API_KEY": langchain_marker,
            }
        )
        with mock.patch.dict(sys.modules, {"streamlit": fake_streamlit}):
            with mock.patch.dict(os.environ, env, clear=True):
                assert tracing.maybe_enable_langsmith_tracing() is True
                with pytest.raises(ValueError, match="No API key found") as exc_info:
                    resolve_llm_provider_config(api_key=api_key_input)

        message = str(exc_info.value)
        assert langsmith_marker not in message
        assert langchain_marker not in message
        assert socket_connect_guard[0] == []

    @pytest.mark.parametrize("provider", ["openai", "anthropic", "azure_openai"])
    @pytest.mark.parametrize(
        "api_key_input",
        [
            "LANGSMITH_API_KEY",
            "\tLANGSMITH_API_KEY\n",
            "LANGCHAIN_API_KEY",
            "\n LANGCHAIN_API_KEY \t",
        ],
    )
    def test_tracing_var_references_never_construct_client_via_create_llm(
        self,
        monkeypatch: pytest.MonkeyPatch,
        socket_connect_guard,
        provider: str,
        api_key_input: str,
    ) -> None:
        import pa_core.llm.provider as provider_module
        import pa_core.llm.tracing as tracing

        monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
        marker = "synthetic-client-guard-langsmith-2697"
        preexisting = "synthetic-client-guard-langchain-2697"
        created_configs: list[object] = []

        def recording_create_llm(cfg: object) -> object:
            created_configs.append(cfg)
            return object()

        monkeypatch.setattr(provider_module, "create_llm", recording_create_llm)

        env = {
            "LANGSMITH_API_KEY": marker,
            "LANGCHAIN_API_KEY": preexisting,
            "PA_LLM_BASE_URL": "https://configured-azure.example.invalid",
            "PA_LLM_API_VERSION": "2025-01-01",
        }
        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with mock.patch.dict(os.environ, env, clear=True):
                assert tracing.maybe_enable_langsmith_tracing() is True
                with pytest.raises(ValueError, match="No API key found") as exc_info:
                    cfg = resolve_llm_provider_config(provider=provider, api_key=api_key_input)
                    provider_module.create_llm(cfg)

        assert created_configs == []
        message = str(exc_info.value)
        assert marker not in message
        assert preexisting not in message
        assert socket_connect_guard[0] == []

    def test_valid_provider_env_refs_and_literals_still_resolve_with_tracing_set(
        self, monkeypatch: pytest.MonkeyPatch, socket_connect_guard
    ) -> None:
        import pa_core.llm.tracing as tracing

        monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
        tracing_marker = "synthetic-tracing-only-2697"
        env = {
            "LANGSMITH_API_KEY": tracing_marker,
            "OPENAI_API_KEY": "synthetic-openai-env",
            "CLAUDE_API_STRANSKE": "synthetic-anthropic-env",
            "PA_STREAMLIT_API_KEY": "synthetic-azure-env",
            "PA_LLM_BASE_URL": "https://configured-azure.example.invalid",
            "PA_LLM_API_VERSION": "2025-01-01",
        }
        with mock.patch.dict(sys.modules, {"streamlit": None}):
            with mock.patch.dict(os.environ, env, clear=True):
                assert tracing.maybe_enable_langsmith_tracing() is True

                openai_env_cfg = resolve_llm_provider_config(
                    provider="openai", api_key="OPENAI_API_KEY"
                )
                assert openai_env_cfg.credentials["api_key"] == "synthetic-openai-env"

                anthropic_env_cfg = resolve_llm_provider_config(
                    provider="anthropic", api_key="  CLAUDE_API_STRANSKE  "
                )
                assert anthropic_env_cfg.credentials["api_key"] == "synthetic-anthropic-env"

                azure_env_cfg = resolve_llm_provider_config(
                    provider="azure_openai", api_key="PA_STREAMLIT_API_KEY"
                )
                assert azure_env_cfg.credentials["api_key"] == "synthetic-azure-env"
                assert azure_env_cfg.credentials["azure_endpoint"] == (
                    "https://configured-azure.example.invalid"
                )
                assert azure_env_cfg.credentials["api_version"] == "2025-01-01"

                for provider, literal in (
                    ("openai", "sk-literal-openai-override-2697"),
                    ("anthropic", "sk-literal-anthropic-override-2697"),
                    ("azure_openai", "sk-literal-azure-override-2697"),
                ):
                    literal_cfg = resolve_llm_provider_config(
                        provider=provider, api_key=f"  {literal}  "
                    )
                    assert literal_cfg.credentials["api_key"] == literal
                    assert literal_cfg.credentials["api_key"] != tracing_marker

        assert socket_connect_guard[0] == []


# ===================================================================
# No secrets in test output
# ===================================================================


class TestNoSecretsLeaked:
    """Verify that test execution produces no secret-like output."""

    def test_sanitize_never_leaks(self, capsys: pytest.CaptureFixture[str]) -> None:
        key = "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz01234"
        result = sanitize_api_key(key)
        print(result)
        captured = capsys.readouterr()
        assert key not in captured.out
        assert key not in captured.err
        assert not _SECRET_PATTERN.search(captured.out)


# Bounded audit guard: explicit session-key assignments and provider-exception logs.
# This is not a general Python taint analyzer; behavioral probes remain necessary.
def _credential_boundary_findings(source: str) -> list[str]:
    tree = ast.parse(source)
    findings = []
    for node in ast.walk(tree):
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        if (
            any(isinstance(t, ast.Name) and t.id == "api_key_key" for t in targets)
            and node.value is not None
        ):
            names = {part.id for part in ast.walk(node.value) if isinstance(part, ast.Name)}
            if not names.intersection({"provider", "current_provider"}):
                findings.append("unscoped-api-key-assignment")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and node.args
        ):
            if (
                ast.unparse(node.func.value) == "st.session_state"
                and ast.unparse(node.args[0]) == "_CONFIG_CHAT_API_KEY_KEY"
            ):
                findings.append("config-chat-unscoped-key")
        if isinstance(node, ast.ExceptHandler) and node.name:
            for call in ast.walk(node):
                if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
                    continue
                if ast.unparse(call.func.value) != "logger":
                    continue
                names = {
                    part.id
                    for arg in [*call.args, *(keyword.value for keyword in call.keywords)]
                    for part in ast.walk(arg)
                    if isinstance(part, ast.Name)
                }
                traceback = call.func.attr == "exception" or any(
                    k.arg == "exc_info"
                    and not (isinstance(k.value, ast.Constant) and k.value.value is False)
                    for k in call.keywords
                )
                if node.name in names or traceback:
                    findings.append("raw-provider-exception-log")
    return findings


def test_credential_audit_guard_matches_only_documented_existing_gap() -> None:
    root = Path(__file__).resolve().parents[1]
    allowed: dict[str, list[str]] = {}
    paths = [
        "dashboard/components/explain_results.py",
        "dashboard/components/comparison_llm.py",
        "dashboard/pages/3_Scenario_Wizard.py",
        "pa_core/llm/compare_runs.py",
        "pa_core/llm/result_explain.py",
    ]
    for relative in paths:
        actual = _credential_boundary_findings((root / relative).read_text(encoding="utf-8"))
        assert sorted(actual) == allowed.get(relative, []), (relative, actual)
    # Preserve multiplicity: any unscoped key read or raw provider exception log
    # in these modules must fail this equality; no allow-list entries remain.


@pytest.mark.parametrize(
    "source,expected",
    [
        ('api_key_key = f"api::{run_key}"', "unscoped-api-key-assignment"),
        ('api_key_key: str = f"api::{run_key}"', "unscoped-api-key-assignment"),
        (
            'try:\n    invoke()\nexcept Exception as exc:\n    logger.warning("failed %s", str(exc))',
            "raw-provider-exception-log",
        ),
        (
            'try:\n    invoke()\nexcept Exception as exc:\n    logger.warning("failed", exc_info=True)',
            "raw-provider-exception-log",
        ),
        (
            'try:\n    invoke()\nexcept Exception as exc:\n    logger.warning("failed", extra={"error": str(exc)})',
            "raw-provider-exception-log",
        ),
    ],
)
def test_credential_audit_guard_rejects_unscoped_keys_and_raw_logs(source, expected):
    assert expected in _credential_boundary_findings(source)


def test_credential_audit_guard_counts_each_unscoped_config_chat_read():
    source = """
def existing_path():
    return st.session_state.get(_CONFIG_CHAT_API_KEY_KEY)

def new_path():
    return st.session_state.get(_CONFIG_CHAT_API_KEY_KEY)
"""
    findings = _credential_boundary_findings(source)
    assert sum(finding == "config-chat-unscoped-key" for finding in findings) == 2


def test_credential_audit_guard_survives_non_utf8_locale(monkeypatch):
    original_read = Path.read_text
    scanned = []

    def locale_read(path, encoding=None, errors=None):
        if path.name in {
            "explain_results.py",
            "comparison_llm.py",
            "3_Scenario_Wizard.py",
            "compare_runs.py",
            "result_explain.py",
        }:
            scanned.append(path.name)
            return original_read(path, encoding=encoding or "ascii", errors=errors)
        return original_read(path, encoding=encoding, errors=errors)

    monkeypatch.setattr(Path, "read_text", locale_read)
    test_credential_audit_guard_matches_only_documented_existing_gap()
    assert len(scanned) == 5


# Source #2370: offline settings-to-factory contracts. These execute real SDK
# constructors only; any socket or HTTP attempt is a test failure.
@pytest.mark.parametrize("provider", ["openai", "anthropic", "azure_openai"])
def test_audit_provider_options_reach_real_offline_constructor(monkeypatch, provider):
    pytest.importorskip("langchain_anthropic" if provider == "anthropic" else "langchain_openai")
    import socket

    httpx = pytest.importorskip("httpx")

    from dashboard.components import llm_settings
    from pa_core.llm.provider import create_llm

    attempted = []

    def deny_network(*args, **kwargs):
        attempted.append("network")
        raise AssertionError("offline constructor audit must not contact a provider")

    monkeypatch.setattr(socket, "getaddrinfo", deny_network)
    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(httpx.Client, "send", deny_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", deny_network)
    monkeypatch.setattr(llm_settings, "read_secret", lambda name: None)
    with mock.patch.dict(os.environ, {}, clear=True):
        config = llm_settings.resolve_llm_provider_config(
            provider=provider,
            model="audit-model",
            api_key="audit-explicit-provider-key",
            base_url="https://audit.example.invalid",
            api_version="2024-10-21",
            org="audit-organization",
        )
        if provider == "anthropic":
            assert "organization" not in config.client_kwargs
        client = create_llm(config)
    assert (client.model if provider == "anthropic" else client.model_name) == "audit-model"
    assert config.credentials["api_key"] == "audit-explicit-provider-key"
    if provider == "anthropic":
        assert config.client_kwargs == {"base_url": "https://audit.example.invalid"}
        assert client.anthropic_api_key.get_secret_value() == "audit-explicit-provider-key"
        assert client.anthropic_api_url == "https://audit.example.invalid"
        assert "organization" not in client.model_kwargs
    else:
        assert config.client_kwargs["organization"] == "audit-organization"
        assert client.openai_api_key.get_secret_value() == "audit-explicit-provider-key"
        assert client.openai_organization == "audit-organization"
        if provider == "azure_openai":
            assert "base_url" not in config.client_kwargs
            assert client.azure_endpoint == "https://audit.example.invalid"
            assert client.openai_api_version == "2024-10-21"
        else:
            assert client.openai_api_base == "https://audit.example.invalid"
    assert attempted == []


@pytest.mark.parametrize("provider", ["openai", "anthropic", "azure_openai"])
def test_audit_tracing_only_key_never_authorizes_provider(monkeypatch, provider):
    from dashboard.components import llm_settings

    secrets = {"LANGSMITH_API_KEY": "audit-tracing-only-key"}
    monkeypatch.setattr(llm_settings, "read_secret", secrets.get)
    with pytest.raises(ValueError, match="No API key found") as error:
        llm_settings.resolve_llm_provider_config(provider=provider)
    assert "audit-tracing-only-key" not in str(error.value)


def test_audit_resolver_switch_has_no_sticky_provider_key(monkeypatch):
    from dashboard.components import llm_settings

    secrets = {
        "OPENAI_API_KEY": "audit-openai-only",
        "CLAUDE_API_STRANSKE": "audit-anthropic-only",
        "AZURE_OPENAI_API_KEY": "audit-not-an-automatic-azure-default",
        "LANGSMITH_API_KEY": "audit-tracing-only",
    }
    monkeypatch.setattr(llm_settings, "read_secret", secrets.get)
    for provider in ("openai", "anthropic", "openai"):
        config = llm_settings.resolve_llm_provider_config(provider=provider)
        assert (
            config.credentials["api_key"]
            == secrets["OPENAI_API_KEY" if provider == "openai" else "CLAUDE_API_STRANSKE"]
        )
    # This dashboard intentionally requires Azure's explicit key/shared override.
    with pytest.raises(ValueError, match="No API key found"):
        llm_settings.resolve_llm_provider_config(provider="azure_openai")
    secrets["PA_STREAMLIT_API_KEY"] = "audit-explicit-shared-override"
    assert llm_settings.default_api_key("anthropic") == "audit-explicit-shared-override"


def test_audit_dashboard_resolver_entrypoint_inventory_is_complete():
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    observed = set()
    for path in (root / "dashboard").rglob("*.py"):
        tree = ast.parse(path.read_text())
        if any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "resolve_llm_provider_config"
            for node in ast.walk(tree)
        ):
            observed.add(path.relative_to(root).as_posix())
    assert observed == {
        "dashboard/components/explain_results.py",
        "dashboard/components/comparison_llm.py",
        "dashboard/pages/3_Scenario_Wizard.py",
    }, "Update the provider settings audit when a dashboard resolver caller changes"


def test_render_llm_settings_expander_preserves_azure_fields_across_provider_switches(
    monkeypatch,
) -> None:
    """Azure endpoint and API version survive widget cleanup across Azure -> OpenAI -> Azure."""
    from contextlib import nullcontext

    from dashboard.components import llm_settings

    secrets = {
        "PA_LLM_BASE_URL": "https://env-default.example.invalid",
        "PA_LLM_API_VERSION": "2024-02-01",
    }
    monkeypatch.setattr(llm_settings, "read_secret", secrets.get)

    class _FakeStreamlit:
        def __init__(self) -> None:
            self.session_state: dict[str, str] = {}

        def expander(self, _label: str, expanded: bool = False):
            return nullcontext()

        def selectbox(self, _label: str, options: list[str], index: int, key: str) -> str:
            self.session_state.setdefault(key, options[index])
            return self.session_state[key]

        def text_input(
            self,
            _label: str,
            value: str = "",
            key: str = "",
            type: str | None = None,
            help: str | None = None,
        ) -> str:
            self.session_state.setdefault(key, value)
            return self.session_state[key]

    fake_st = _FakeStreamlit()

    # Select Azure: initializes from environment defaults on first visit.
    fake_st.session_state["wizard_config_chat_provider"] = "azure_openai"
    first = llm_settings.render_llm_settings_expander(
        key_prefix="wizard_config_chat",
        include_azure_fields=True,
        st_module=fake_st,
    )
    assert first["base_url"] == "https://env-default.example.invalid"
    assert first["api_version"] == "2024-02-01"

    # User enters explicit Azure endpoint and API version overrides.
    fake_st.session_state["wizard_config_chat_base_url"] = "https://custom-azure.example.invalid"
    fake_st.session_state["wizard_config_chat_api_version"] = "2025-01-01"
    updated = llm_settings.render_llm_settings_expander(
        key_prefix="wizard_config_chat",
        include_azure_fields=True,
        st_module=fake_st,
    )
    assert updated["base_url"] == "https://custom-azure.example.invalid"
    assert updated["api_version"] == "2025-01-01"

    # Switch to OpenAI: simulate Streamlit removing unrendered Azure widget keys.
    fake_st.session_state["wizard_config_chat_provider"] = "openai"
    fake_st.session_state.pop("wizard_config_chat_base_url", None)
    fake_st.session_state.pop("wizard_config_chat_api_version", None)
    openai_settings = llm_settings.render_llm_settings_expander(
        key_prefix="wizard_config_chat",
        include_azure_fields=True,
        st_module=fake_st,
    )
    assert openai_settings["base_url"] == ""
    assert openai_settings["api_version"] == ""

    # Switch back to Azure: saved overrides must be restored instead of env defaults.
    fake_st.session_state["wizard_config_chat_provider"] = "azure_openai"
    restored = llm_settings.render_llm_settings_expander(
        key_prefix="wizard_config_chat",
        include_azure_fields=True,
        st_module=fake_st,
    )
    assert restored["base_url"] == "https://custom-azure.example.invalid"
    assert restored["api_version"] == "2025-01-01"
    assert fake_st.session_state["wizard_config_chat_base_url"] == (
        "https://custom-azure.example.invalid"
    )
    assert fake_st.session_state["wizard_config_chat_api_version"] == "2025-01-01"
