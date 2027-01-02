from __future__ import annotations

import json
import os
import runpy
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import streamlit as st

import dashboard.components.config_chat as config_chat_module
from dashboard.components import llm_settings
from pa_core.llm.compare_runs import LLM_USER_PROMPT_MESSAGE_SPEC
from pa_core.llm.config_patch import validate_patch_dict
from pa_core.llm.config_patch_chain import (
    CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET,
    CONFIG_CHAT_SMOKE_INSTRUCTION,
    ConfigPatchChainResult,
    assert_exact_provider_config_chat_patch,
)
from pa_core.wizard_schema import AnalysisMode, get_default_config
from tests.conftest import disable_langsmith_sdk_tracing

# Executable witness for provider-settings isolation audit (#2370 / issue #2570).
# Supersedes the historical AST capture in docs/reports/provider-settings-audit-witness.json.
_CONFIG_CHAT_WITNESS_MODULE = "tests/test_wizard_config_chat_flow.py"
_CONFIG_CHAT_PROVIDER_ISOLATION_WITNESS_TESTS = (
    "test_audit_reproduces_config_chat_unscoped_override_without_network",
    "test_wizard_config_chat_apptest_provider_isolation_and_secret_free_outputs",
    "test_config_chat_wizard_session_keys_match_llm_settings_contract",
)
# Phrases the isolation audit must attribute to each executable witness case.
_CONFIG_CHAT_WITNESS_BEHAVIOR_MARKERS: dict[str, tuple[str, ...]] = {
    "test_audit_reproduces_config_chat_unscoped_override_without_network": (
        "legacy unscoped",
        "provider-scoped",
        "socket_connect_guard",
        "recording `create_llm`",
    ),
    "test_wizard_config_chat_apptest_provider_isolation_and_secret_free_outputs": (
        "offline Wizard `AppTest`",
        "OpenAI, Anthropic, and Azure",
        "secret-free",
        "fleet NDJSON",
        "YAML download",
    ),
    "test_config_chat_wizard_session_keys_match_llm_settings_contract": (
        "wizard_config_chat_*",
        "render_llm_settings_expander",
        "legacy unscoped api key",
    ),
}
_CONFIG_CHAT_INVENTORY_ROW_MARKERS = (
    "wizard_config_chat",
    "::{provider}",
    "legacy unscoped",
    "Azure endpoint/API version widgets passed only for `azure_openai`",
    "test_audit_reproduces_config_chat_unscoped_override_without_network",
    "test_wizard_config_chat_apptest_provider_isolation_and_secret_free_outputs",
    "test_config_chat_wizard_session_keys_match_llm_settings_contract",
    "secret-free",
    "widget-driven provider switching",
)
# Live-endpoint boundaries the isolation report must name outside executable witnesses.
_CONFIG_CHAT_LIVE_ENDPOINT_UNVERIFIED_MARKERS = (
    "live remote model requests",
    "endpoint compatibility across provider accounts",
    "malicious exception attributes",
    "LangSmith/trace URL contents",
    "third-party SDK logging",
    "trace payloads",
    "browser operation",
)

_CONFIG_CHAT_INSTRUCTION = "increase simulations to 5000"
_CONFIG_CHAT_INSTALL_NOTICE = "LLM features unavailable. Install .[llm] to enable Config Chat."
# Pre-fix readback at e1ec34c8: configured credentials + missing optional deps still
# applied heuristics but omitted missing_extra labeling and the install notice.
_LEGACY_MISSING_EXTRA_READBACK = {"risk_flags": [], "install_notice": None}
# Recorded keepalive verification (input, observed missing-extra output, provider control).
_CONFIG_CHAT_MISSING_EXTRA_VERIFICATION: dict[str, Any] = {
    "instruction": _CONFIG_CHAT_INSTRUCTION,
    "missing_extra_observed": {
        "risk_flags": ["missing_extra"],
        "install_notice": _CONFIG_CHAT_INSTALL_NOTICE,
        "summary": "Applied heuristic instruction parsing.",
        "n_simulations": 5000,
    },
    "configured_provider_control": {
        "risk_flags": [],
        "install_notice": None,
        "summary": "Provider patch accepted.",
        "n_simulations": 8000,
    },
}


class _ConfigChatPanelColumnContext:
    def __enter__(self) -> "_ConfigChatPanelColumnContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class _ConfigChatPanelFakeStreamlit:
    """Minimal Streamlit stub for exercising render_config_chat_panel."""

    def __init__(
        self, *, button_values: dict[str, bool], session_state: dict[str, Any] | None = None
    ):
        self.button_values = dict(button_values)
        self.session_state: dict[str, Any] = session_state or {}
        self.messages: list[tuple[str, str]] = []

    def subheader(self, message: str) -> None:
        self.messages.append(("subheader", message))

    def caption(self, message: str) -> None:
        self.messages.append(("caption", message))

    def text_area(self, label: str, value: str, key: str, help: str) -> str:
        self.session_state.setdefault(key, value)
        return str(self.session_state[key])

    def columns(self, n: int) -> list[_ConfigChatPanelColumnContext]:
        return [_ConfigChatPanelColumnContext() for _ in range(n)]

    def button(self, label: str, key: str) -> bool:
        return bool(self.button_values.get(key, False))

    def warning(self, message: str) -> None:
        self.messages.append(("warning", message))

    def error(self, message: str) -> None:
        self.messages.append(("error", message))

    def success(self, message: str) -> None:
        self.messages.append(("success", message))

    def info(self, message: str) -> None:
        self.messages.append(("info", message))

    def markdown(self, message: str) -> None:
        self.messages.append(("markdown", message))

    def code(self, body: str, language: str | None = None) -> None:
        self.messages.append(("code", body))


def _heuristic_preview_dict(result: ConfigPatchChainResult) -> dict[str, Any]:
    """Preview-shaped dict from a heuristic ConfigPatchChainResult (wizard install_notice rule)."""
    risk_flags = list(result.risk_flags)
    install_notice = _CONFIG_CHAT_INSTALL_NOTICE if "missing_extra" in risk_flags else None
    return {
        "patch": {
            "set": dict(result.patch.set),
            "merge": dict(result.patch.merge),
            "remove": list(result.patch.remove),
        },
        "summary": result.summary,
        "risk_flags": risk_flags,
        "install_notice": install_notice,
    }


def _matches_legacy_missing_extra_readback(preview: dict[str, Any]) -> bool:
    """Silent heuristic fallback before missing_extra labeling (e1ec34c8 and earlier)."""
    set_ops = preview.get("patch", {}).get("set", {})
    return (
        preview.get("install_notice") is None
        and "missing_extra" not in preview.get("risk_flags", [])
        and set_ops.get("n_simulations") == 5000
        and preview.get("summary") == "Applied heuristic instruction parsing."
    )


def _assert_missing_extra_install_contract(preview: dict[str, Any]) -> None:
    """Post-fix contract: offline heuristics plus actionable install notice."""
    observed = _CONFIG_CHAT_MISSING_EXTRA_VERIFICATION["missing_extra_observed"]
    assert preview["patch"]["set"]["n_simulations"] == observed["n_simulations"]
    assert preview["summary"] == observed["summary"]
    assert preview["risk_flags"] == observed["risk_flags"]
    assert preview["install_notice"] == observed["install_notice"]
    assert "llm_fallback_heuristic" not in preview["risk_flags"]
    assert not _matches_legacy_missing_extra_readback(preview)


def _assert_configured_provider_control(preview: dict[str, Any]) -> None:
    control = _CONFIG_CHAT_MISSING_EXTRA_VERIFICATION["configured_provider_control"]
    assert preview.get("install_notice") == control["install_notice"]
    assert preview["risk_flags"] == control["risk_flags"]
    assert preview["patch"]["set"]["n_simulations"] == control["n_simulations"]
    assert preview["summary"] == control["summary"]


def _assert_missing_extra_vs_configured_provider_contrast(
    missing_extra_preview: dict[str, Any],
    configured_preview: dict[str, Any],
) -> None:
    """Same verification input: label missing extras without breaking healthy provider previews."""
    assert missing_extra_preview["risk_flags"] != configured_preview["risk_flags"]
    assert "missing_extra" in missing_extra_preview["risk_flags"]
    assert "missing_extra" not in configured_preview["risk_flags"]
    assert missing_extra_preview.get("install_notice") == _CONFIG_CHAT_INSTALL_NOTICE
    assert configured_preview.get("install_notice") is None
    assert not _matches_legacy_missing_extra_readback(missing_extra_preview)


def _mute_streamlit_ui(module: dict, monkeypatch) -> None:
    for name in ("success", "warning", "error", "caption", "markdown", "code", "info"):
        monkeypatch.setattr(module["st"], name, lambda *args, **kwargs: None)


def test_config_chat_provider_isolation_witness_tests_registered() -> None:
    """Isolation audit (#2370) cites these tests; keep names aligned with the report."""
    current_module = sys.modules[__name__]
    for name in _CONFIG_CHAT_PROVIDER_ISOLATION_WITNESS_TESTS:
        assert hasattr(current_module, name), name
        assert callable(getattr(current_module, name))


def test_config_chat_provider_isolation_witness_artifact_aligned() -> None:
    """Stale AST witness JSON must list the same executable cases as this module."""
    witness_path = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "reports"
        / "provider-settings-audit-witness.json"
    )
    payload = json.loads(witness_path.read_text(encoding="utf-8"))
    listed = payload.get("current_witness_tests", [])
    expected = [
        f"{_CONFIG_CHAT_WITNESS_MODULE}::{name}"
        for name in _CONFIG_CHAT_PROVIDER_ISOLATION_WITNESS_TESTS
    ]
    assert listed == expected, (listed, expected)
    assert payload.get("same_unscoped_override_reused") is True
    assert "superseded_by" in payload


def test_provider_settings_isolation_audit_documents_config_chat_witness() -> None:
    """Acceptance lock: audit report cites witness tests, history, and endpoint caveats."""
    repo_root = Path(__file__).resolve().parents[1]
    audit_text = (
        repo_root / "docs" / "reports" / "provider-settings-isolation-audit.md"
    ).read_text(encoding="utf-8")
    llm_audit_text = (repo_root / "docs" / "llm-credential-isolation-audit.md").read_text(
        encoding="utf-8"
    )

    witness_section = audit_text.split("### Current witness (executable tests)", 1)[1].split(
        "### Remaining live endpoint behavior", 1
    )[0]
    config_chat_row = next(
        line
        for line in audit_text.splitlines()
        if "_build_config_chat_llm_invoke" in line and line.strip().startswith("|")
    )
    for marker in _CONFIG_CHAT_INVENTORY_ROW_MARKERS:
        assert marker in config_chat_row, marker

    for name in _CONFIG_CHAT_PROVIDER_ISOLATION_WITNESS_TESTS:
        assert name in audit_text, name
        bullet = next(
            line
            for line in witness_section.splitlines()
            if name in line and line.strip().startswith("-")
        )
        for marker in _CONFIG_CHAT_WITNESS_BEHAVIOR_MARKERS[name]:
            assert marker in bullet, (name, marker, bullet)

    assert "_build_config_chat_llm_invoke" in audit_text
    assert "::{provider}" in audit_text
    assert "Historical observation (2026-10-19" in audit_text
    assert "Current disposition (2026-12-04" in audit_text
    assert "Original #2370 inventory baseline" in audit_text
    assert "Current witness (executable tests)" in audit_text

    evidence_block = audit_text.split("## Config Chat isolation evidence", 1)[1]
    pre_historical = evidence_block.split("### Historical observation", 1)[0]
    assert "same_unscoped_override_reused" not in pre_historical
    historical_only = evidence_block.split("### Historical observation", 1)[1].split(
        "### Current witness (executable tests)", 1
    )[0]
    assert "same_unscoped_override_reused" in historical_only
    assert "superseded" in historical_only.lower()
    assert "### Remaining live endpoint behavior (unverified locally)" in audit_text
    assert "docs/llm-credential-isolation-audit.md" in audit_text
    assert "provider-settings-audit-witness.json" in audit_text

    live_endpoint_section = audit_text.split(
        "### Remaining live endpoint behavior (unverified locally)", 1
    )[1].split("## Validation and its limits", 1)[0]
    normalized_live_endpoint = " ".join(live_endpoint_section.split())
    for phrase in _CONFIG_CHAT_LIVE_ENDPOINT_UNVERIFIED_MARKERS:
        assert phrase in normalized_live_endpoint, phrase
    assert "Live remote" in config_chat_row
    assert "unverified" in config_chat_row.lower()

    assert "Remaining live endpoint behavior" in llm_audit_text
    assert "provider-settings-isolation-audit.md" in llm_audit_text


_CONFIG_CHAT_LLM_SETTINGS_PREFIX = "wizard_config_chat"


def test_config_chat_wizard_session_keys_match_llm_settings_contract(monkeypatch) -> None:
    """Cross-check provider-settings-isolation-audit.md against the wizard invoke path."""
    monkeypatch.setattr(llm_settings, "read_secret", lambda name: None)
    module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
    prefix = _CONFIG_CHAT_LLM_SETTINGS_PREFIX

    assert module["_CONFIG_CHAT_PROVIDER_KEY"] == f"{prefix}_provider"
    assert module["_CONFIG_CHAT_MODEL_KEY"] == f"{prefix}_model"
    assert module["_CONFIG_CHAT_API_KEY_KEY"] == f"{prefix}_api_key"
    assert module["_CONFIG_CHAT_BASE_URL_KEY"] == f"{prefix}_base_url"
    assert module["_CONFIG_CHAT_API_VERSION_KEY"] == f"{prefix}_api_version"

    provider = "anthropic"
    scoped_api_key = f"{module['_CONFIG_CHAT_API_KEY_KEY']}::{provider}"
    assert scoped_api_key == f"{prefix}_api_key::{provider}"

    saved_api_key = f"{scoped_api_key}::saved"
    assert saved_api_key == f"{prefix}_api_key::{provider}::saved"

    st.session_state.clear()
    try:
        st.session_state[module["_CONFIG_CHAT_API_KEY_KEY"]] = "legacy-unscoped"
        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = provider

        invoke, resolved_provider, _, reason = module["_build_config_chat_llm_invoke"]()

        assert module["_CONFIG_CHAT_API_KEY_KEY"] not in st.session_state
        assert invoke is None
        assert resolved_provider == provider
        assert reason == "missing_key"
    finally:
        st.session_state.clear()


def test_preview_generates_diff_without_mutating_live_config(monkeypatch) -> None:
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        _mute_streamlit_ui(module, monkeypatch)

        config = get_default_config(AnalysisMode.RETURNS)
        config.n_simulations = 1000
        config.sleeve_max_breach = 0.2
        st.session_state["wizard_config"] = config

        module["_preview_config_chat_change"](
            "increase simulations to 5000 and reduce breach tolerance"
        )

        preview = st.session_state.get(module["_CONFIG_CHAT_PREVIEW_KEY"])
        assert isinstance(preview, dict)
        assert st.session_state["wizard_config"].n_simulations == 1000
        assert "n_simulations" in preview["unified_diff"]
        assert preview["patch"]["set"]["n_simulations"] == 5000
    finally:
        st.session_state.clear()


def test_apply_validate_blocks_invalid_patch_without_mutation(monkeypatch) -> None:
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        _mute_streamlit_ui(module, monkeypatch)

        config = get_default_config(AnalysisMode.RETURNS)
        config.n_months = 12
        st.session_state["wizard_config"] = config
        st.session_state[module["_CONFIG_CHAT_PREVIEW_KEY"]] = {
            "patch": {"set": {"n_months": 0}, "merge": {}, "remove": []},
            "instruction": "set months to 0",
        }

        module["_apply_preview_patch"](validate_first=True)

        assert st.session_state["wizard_config"].n_months == 12
        assert st.session_state.get(module["_CONFIG_CHAT_HISTORY_KEY"], []) == []
    finally:
        st.session_state.clear()


def test_revert_restores_previous_config_and_session_mirrors(monkeypatch) -> None:
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        _mute_streamlit_ui(module, monkeypatch)

        config = get_default_config(AnalysisMode.RETURNS)
        config.total_fund_capital = 700.0
        st.session_state["wizard_config"] = config
        st.session_state["wizard_total_fund_capital"] = 700.0
        st.session_state[module["_CONFIG_CHAT_PREVIEW_KEY"]] = {
            "patch": {"set": {"total_fund_capital": 900.0}, "merge": {}, "remove": []},
            "instruction": "set total capital to 900",
        }

        module["_apply_preview_patch"](validate_first=False)
        assert st.session_state["wizard_config"].total_fund_capital == 900.0
        assert st.session_state["wizard_total_fund_capital"] == 900.0

        module["_revert_config_chat_change"]()
        assert st.session_state["wizard_config"].total_fund_capital == 700.0
        assert st.session_state["wizard_total_fund_capital"] == 700.0
    finally:
        st.session_state.clear()


def test_wizard_initial_provider_honors_environment_and_tracing_only_has_no_client(
    monkeypatch, socket_connect_guard
):
    import sys
    from types import SimpleNamespace

    from dashboard.components import llm_settings

    class Prompt:
        @staticmethod
        def from_messages(messages):
            return Prompt()

        def __or__(self, client):
            return client

    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=Prompt)
    )

    st.session_state.clear()
    env = {"PA_LLM_PROVIDER": "anthropic", "CLAUDE_API_STRANSKE": "synthetic-anthropic"}
    monkeypatch.setattr(llm_settings, "read_secret", env.get)
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        captured = []

        def factory(config):
            captured.append(config)
            return SimpleNamespace(invoke=lambda prompt: SimpleNamespace(content="safe"))

        # runpy returns the globals mapping used by the builder.
        module["_build_config_chat_llm_invoke"].__globals__["create_llm"] = factory
        invoke, provider, _, unavailable_reason = module["_build_config_chat_llm_invoke"]()
        assert invoke is not None
        assert provider == "anthropic"
        assert unavailable_reason is None
        assert captured[-1].credentials["api_key"] == "synthetic-anthropic"
        env.clear()
        env["LANGSMITH_API_KEY"] = "synthetic-tracing"
        invoke, _, _, unavailable_reason = module["_build_config_chat_llm_invoke"]()
        assert unavailable_reason == "missing_key"
        assert invoke is None
        assert len(captured) == 1
        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


@pytest.mark.parametrize("provider", ["openai", "anthropic", "azure_openai"])
@pytest.mark.parametrize(
    "raw_key_input",
    [
        "",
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
        "both_with_tracing_setup",
    ],
)
def test_config_chat_tracing_env_var_input_never_constructs_client_or_leaks_marker(
    monkeypatch, socket_connect_guard, provider, raw_key_input, env_mode
) -> None:
    import os
    from unittest import mock

    import pa_core.llm.tracing as tracing

    marker = "synthetic-config-chat-tracing-marker-2697"
    preexisting_marker = "synthetic-config-chat-preexisting-langchain-2697"
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
    monkeypatch.setattr(st, "secrets", {})
    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=object)
    )

    env: dict[str, str] = {}
    if provider == "azure_openai":
        env["PA_LLM_BASE_URL"] = "https://configured-azure.example.invalid"
        env["PA_LLM_API_VERSION"] = "2025-01-01"
    if env_mode in {"before_tracing_setup", "after_tracing_setup"}:
        env["LANGSMITH_API_KEY"] = marker
    elif env_mode == "preexisting_langchain":
        env["LANGCHAIN_API_KEY"] = preexisting_marker
    else:
        env["LANGSMITH_API_KEY"] = marker
        env["LANGCHAIN_API_KEY"] = preexisting_marker

    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        config.n_simulations = 1000
        st.session_state["wizard_config"] = config
        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = provider
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::{provider}"] = raw_key_input
        if provider == "azure_openai":
            st.session_state[module["_CONFIG_CHAT_BASE_URL_KEY"]] = (
                "https://configured-azure.example.invalid"
            )
            st.session_state[module["_CONFIG_CHAT_API_VERSION_KEY"]] = "2025-01-01"

        created_configs: list[Any] = []

        def recording_factory(provider_config: Any) -> Any:
            created_configs.append(provider_config)
            return SimpleNamespace(invoke=lambda _prompt: SimpleNamespace(content="{}"))

        module["_build_config_chat_llm_invoke"].__globals__["create_llm"] = recording_factory

        with mock.patch.dict(os.environ, env, clear=True):
            if env_mode == "after_tracing_setup":
                assert tracing.maybe_enable_langsmith_tracing() is True
                assert os.environ["LANGCHAIN_API_KEY"] == marker
            elif env_mode == "both_with_tracing_setup":
                assert tracing.maybe_enable_langsmith_tracing() is True
                assert os.environ["LANGCHAIN_API_KEY"] == preexisting_marker

            invoke, resolved_provider, _, reason = module["_build_config_chat_llm_invoke"]()
            assert invoke is None
            assert resolved_provider == provider
            assert reason == "missing_key"
            assert created_configs == []

            preview = module["_preview_config_chat_instruction"](_CONFIG_CHAT_INSTRUCTION)
            assert created_configs == []
            assert "missing_key" in preview["risk_flags"]
            assert preview["llm_notice"] == module["_CONFIG_CHAT_MISSING_KEY_NOTICE"]

            panel_fake = _ConfigChatPanelFakeStreamlit(
                button_values={"wizard_config_chat_preview_btn": True},
                session_state={"wizard_config_chat_instruction": _CONFIG_CHAT_INSTRUCTION},
            )
            monkeypatch.setattr(config_chat_module, "st", panel_fake)
            config_chat_module.render_config_chat_panel(
                on_preview=module["_preview_config_chat_instruction"],
                key_prefix="wizard",
            )

        assert created_configs == []
        for secret in (marker, preexisting_marker):
            assert secret not in repr(preview)
            assert secret not in json.dumps(preview, default=str)
            assert all(secret not in msg for _, msg in panel_fake.messages)
        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


@pytest.mark.parametrize(
    ("provider", "raw_key_input", "expected_credential"),
    [
        ("openai", "OPENAI_API_KEY", "synthetic-valid-wizard-openai-2697"),
        ("anthropic", "  CLAUDE_API_STRANSKE  ", "synthetic-valid-wizard-anthropic-2697"),
        ("azure_openai", "PA_STREAMLIT_API_KEY", "synthetic-valid-wizard-azure-2697"),
        ("openai", "  sk-literal-wizard-2697  ", "sk-literal-wizard-2697"),
    ],
)
def test_config_chat_valid_env_ref_and_literal_override_work_with_tracing_enabled(
    monkeypatch, socket_connect_guard, provider, raw_key_input, expected_credential
) -> None:
    import os
    from contextlib import nullcontext
    from unittest import mock

    import pa_core.llm.config_patch_chain as patch_chain
    import pa_core.llm.tracing as tracing

    class _FakePrompt:
        @staticmethod
        def from_messages(_messages: Any) -> "_FakePrompt":
            return _FakePrompt()

        def __or__(self, client: Any) -> Any:
            return client

    tracing_marker = "synthetic-wizard-tracing-only-2697"
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
    monkeypatch.setattr(st, "secrets", {})
    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=_FakePrompt)
    )
    env = {
        "LANGSMITH_API_KEY": tracing_marker,
        "OPENAI_API_KEY": "synthetic-valid-wizard-openai-2697",
        "CLAUDE_API_STRANSKE": "synthetic-valid-wizard-anthropic-2697",
        "PA_STREAMLIT_API_KEY": "synthetic-valid-wizard-azure-2697",
        "PA_LLM_BASE_URL": "https://configured-azure.example.invalid",
        "PA_LLM_API_VERSION": "2025-01-01",
    }

    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        st.session_state["wizard_config"] = config
        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = provider
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::{provider}"] = raw_key_input
        if provider == "azure_openai":
            st.session_state[module["_CONFIG_CHAT_BASE_URL_KEY"]] = (
                "https://configured-azure.example.invalid"
            )
            st.session_state[module["_CONFIG_CHAT_API_VERSION_KEY"]] = "2025-01-01"

        created_configs: list[Any] = []

        def recording_factory(provider_config: Any) -> Any:
            created_configs.append(provider_config)
            return SimpleNamespace(
                invoke=lambda _prompt: SimpleNamespace(
                    content=json.dumps(
                        {
                            "patch": {"set": {"n_simulations": 5000}},
                            "summary": "Updated simulations.",
                            "risk_flags": [],
                        }
                    )
                )
            )

        fleet_events: list[Any] = []
        module["_build_config_chat_llm_invoke"].__globals__["create_llm"] = recording_factory
        monkeypatch.setattr(patch_chain, "_langsmith_tracing_context", lambda **_k: nullcontext())
        monkeypatch.setattr(patch_chain, "record_fleet_event", fleet_events.append)

        with mock.patch.dict(os.environ, env, clear=True):
            assert tracing.maybe_enable_langsmith_tracing() is True
            invoke, resolved_provider, _, reason = module["_build_config_chat_llm_invoke"]()
            assert invoke is not None
            assert resolved_provider == provider
            assert reason is None
            assert len(created_configs) == 1
            assert created_configs[0].credentials["api_key"] == expected_credential
            assert created_configs[0].credentials["api_key"] != tracing_marker

            preview = module["_preview_config_chat_instruction"](_CONFIG_CHAT_INSTRUCTION)
            assert preview["patch"]["set"]["n_simulations"] == 5000
            assert len(fleet_events) == 1
            for secret in (tracing_marker, expected_credential):
                assert secret not in repr(preview)
                assert secret not in json.dumps(preview, default=str)
                assert secret not in repr(fleet_events)

        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


def test_config_chat_missing_extra_explains_offline_fallback(monkeypatch) -> None:
    """Missing optional LLM deps keep heuristics and surface the install notice."""
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        config.n_simulations = 1000
        st.session_state["wizard_config"] = config
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::openai"] = "synthetic-openai"

        globals_ = module["_build_config_chat_llm_invoke"].__globals__

        def _raise_missing_extra(*_args, **_kwargs) -> None:
            raise ModuleNotFoundError("langchain_openai")

        globals_["create_llm"] = _raise_missing_extra
        globals_["resolve_llm_provider_config"] = lambda **_kwargs: SimpleNamespace(
            provider_name="openai",
            model_name="gpt-4o-mini",
        )

        preview_fn = module["_preview_config_chat_instruction"]
        preview = preview_fn(_CONFIG_CHAT_INSTRUCTION)
        _assert_missing_extra_install_contract(preview)

        panel_fake = _ConfigChatPanelFakeStreamlit(
            button_values={"wizard_config_chat_preview_btn": True},
            session_state={"wizard_config_chat_instruction": _CONFIG_CHAT_INSTRUCTION},
        )
        monkeypatch.setattr(config_chat_module, "st", panel_fake)
        config_chat_module.render_config_chat_panel(
            on_preview=module["_preview_config_chat_instruction"],
            key_prefix="wizard",
        )
        assert any(
            kind == "info" and _CONFIG_CHAT_INSTALL_NOTICE in message
            for kind, message in panel_fake.messages
        )
        panel_preview = panel_fake.session_state.get("wizard_config_chat_preview")
        assert isinstance(panel_preview, dict)
        assert panel_preview.get("install_notice") == _CONFIG_CHAT_INSTALL_NOTICE

        wrapped = module["_preview_config_chat_change"](_CONFIG_CHAT_INSTRUCTION)
        assert wrapped["install_notice"] == preview["install_notice"]
        assert st.session_state[module["_CONFIG_CHAT_PREVIEW_KEY"]]["install_notice"] == (
            _CONFIG_CHAT_INSTALL_NOTICE
        )

        st.session_state.clear()
        st.session_state["wizard_config"] = config

        class Prompt:
            @staticmethod
            def from_messages(messages):
                return Prompt()

            def __or__(self, client):
                return client

        monkeypatch.setitem(
            sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=Prompt)
        )

        run_globals = module["_run_config_chat_instruction"].__globals__
        run_globals["create_llm"] = lambda _config: SimpleNamespace(
            invoke=lambda _prompt: SimpleNamespace(content="{}")
        )
        patched = validate_patch_dict({"set": {"n_simulations": 8000}, "merge": {}, "remove": []})
        run_globals["run_config_patch_chain"] = lambda **_kwargs: ConfigPatchChainResult(
            patch=patched,
            summary="Provider patch accepted.",
            risk_flags=[],
            unknown_output_keys=[],
            trace_url=None,
        )
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::openai"] = "synthetic-openai"

        configured = module["_preview_config_chat_instruction"](
            _CONFIG_CHAT_MISSING_EXTRA_VERIFICATION["instruction"]
        )
        _assert_configured_provider_control(configured)
        _assert_missing_extra_vs_configured_provider_contrast(preview, configured)

        assert (
            module["_CONFIG_CHAT_INSTALL_NOTICE"] == _CONFIG_CHAT_INSTALL_NOTICE
        ), "wizard install notice must match verification record"
    finally:
        st.session_state.clear()


def test_config_chat_heuristic_boundary_pins_missing_extra_labeling() -> None:
    """Pin wizard heuristic boundary: only missing_optional_dependency adds missing_extra."""
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        instruction = _CONFIG_CHAT_MISSING_EXTRA_VERIFICATION["instruction"]
        with_missing = module["_heuristic_config_patch_result"](
            instruction,
            config=config,
            missing_optional_dependency=True,
        )
        without_missing = module["_heuristic_config_patch_result"](
            instruction,
            config=config,
            missing_optional_dependency=False,
        )
        assert "missing_extra" in with_missing.risk_flags
        assert "missing_extra" not in without_missing.risk_flags
        assert with_missing.patch.set.get("n_simulations") == without_missing.patch.set.get(
            "n_simulations"
        )
        assert with_missing.summary == without_missing.summary

        st.session_state["wizard_config"] = config
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::openai"] = "synthetic-openai"
        globals_ = module["_build_config_chat_llm_invoke"].__globals__

        def _raise_missing_extra(*_args, **_kwargs) -> None:
            raise ModuleNotFoundError("langchain_openai")

        globals_["create_llm"] = _raise_missing_extra
        globals_["resolve_llm_provider_config"] = lambda **_kwargs: SimpleNamespace(
            provider_name="openai",
            model_name="gpt-4o-mini",
        )
        wizard_preview = module["_preview_config_chat_instruction"](instruction)
        assert wizard_preview["patch"]["set"]["n_simulations"] == 5000
        assert wizard_preview["summary"] == with_missing.summary
        assert "missing_extra" in wizard_preview["risk_flags"]
        assert wizard_preview["install_notice"] == _CONFIG_CHAT_INSTALL_NOTICE
        _assert_missing_extra_install_contract(wizard_preview)
    finally:
        st.session_state.clear()


def test_config_chat_missing_extra_legacy_readback_fails_install_contract() -> None:
    """Pre-fix (e1ec34c8) readback for the same instruction input violates the new contract."""
    observed = _CONFIG_CHAT_MISSING_EXTRA_VERIFICATION["missing_extra_observed"]
    legacy_preview = {
        "patch": {"set": {"n_simulations": observed["n_simulations"]}, "merge": {}, "remove": []},
        "summary": observed["summary"],
        "risk_flags": list(_LEGACY_MISSING_EXTRA_READBACK["risk_flags"]),
        "install_notice": _LEGACY_MISSING_EXTRA_READBACK["install_notice"],
    }
    assert _matches_legacy_missing_extra_readback(legacy_preview)
    with pytest.raises(AssertionError):
        _assert_missing_extra_install_contract(legacy_preview)


def test_config_chat_missing_extra_same_fixture_deliberate_break_readback(monkeypatch) -> None:
    """Same verification input: pre-fix heuristic readback fails; live wizard path passes."""
    instruction = _CONFIG_CHAT_MISSING_EXTRA_VERIFICATION["instruction"]
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        st.session_state["wizard_config"] = config
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::openai"] = "synthetic-openai"

        globals_ = module["_build_config_chat_llm_invoke"].__globals__

        def _raise_missing_extra(*_args, **_kwargs) -> None:
            raise ModuleNotFoundError("langchain_openai")

        globals_["create_llm"] = _raise_missing_extra
        globals_["resolve_llm_provider_config"] = lambda **_kwargs: SimpleNamespace(
            provider_name="openai",
            model_name="gpt-4o-mini",
        )

        live_preview = module["_preview_config_chat_instruction"](instruction)
        _assert_missing_extra_install_contract(live_preview)

        pre_fix = module["_heuristic_config_patch_result"](
            instruction,
            config=config,
            missing_optional_dependency=False,
        )
        legacy_preview = _heuristic_preview_dict(pre_fix)
        assert _matches_legacy_missing_extra_readback(legacy_preview)
        with pytest.raises(AssertionError):
            _assert_missing_extra_install_contract(legacy_preview)
    finally:
        st.session_state.clear()


def test_audit_reproduces_config_chat_unscoped_override_without_network(
    monkeypatch, socket_connect_guard
):
    """Assert Config Chat isolates API keys per provider and discards legacy unscoped state."""
    import sys
    from types import SimpleNamespace

    from dashboard.components import llm_settings

    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=object)
    )
    monkeypatch.setattr(llm_settings, "read_secret", lambda name: None)
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        captured = []
        module["_build_config_chat_llm_invoke"].__globals__["create_llm"] = lambda config: (
            captured.append(config)
        )

        # Legacy unscoped slot must be discarded and never sent to any provider.
        st.session_state[module["_CONFIG_CHAT_API_KEY_KEY"]] = "synthetic-audit-openai"
        for provider in ("openai", "anthropic"):
            st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = provider
            invoke, resolved_provider, _, reason = module["_build_config_chat_llm_invoke"]()
            assert invoke is None
            assert resolved_provider == provider
            assert reason == "missing_key"
            assert module["_CONFIG_CHAT_API_KEY_KEY"] not in st.session_state
        assert captured == []

        # Provider-scoped OpenAI key must never be sent after switching to Anthropic.
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::openai"] = "synthetic-audit-openai"
        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = "openai"
        invoke_openai, provider_openai, _, reason_openai = module["_build_config_chat_llm_invoke"]()
        assert invoke_openai is not None
        assert provider_openai == "openai"
        assert reason_openai is None

        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = "anthropic"
        invoke_anthropic, provider_anthropic, _, reason_anthropic = module[
            "_build_config_chat_llm_invoke"
        ]()
        assert invoke_anthropic is None
        assert provider_anthropic == "anthropic"
        assert reason_anthropic == "missing_key"

        assert [c.provider_name for c in captured] == ["openai"]
        assert [c.credentials["api_key"] for c in captured] == ["synthetic-audit-openai"]
        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


_WIZARD_PAGE_PATH = str(
    Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "3_Scenario_Wizard.py"
)
_CONFIG_CHAT_PAYLOAD_KEY = "wizard_config_chat_preview"


def _offline_wizard_app(monkeypatch, *, step: int = 1):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(llm_settings, "default_api_key", lambda provider=None: None)
    app = AppTest.from_file(_WIZARD_PAGE_PATH)
    app.session_state["wizard_step"] = step
    app.session_state["wizard_config"] = get_default_config(AnalysisMode.RETURNS)
    app = app.run(timeout=60)
    assert not app.exception
    return app


def test_config_chat_real_page_displays_invocation_fallback(monkeypatch, socket_connect_guard):
    """Provider, parse, and telemetry failures keep the heuristic preview visible."""

    class OfflinePrompt:
        @staticmethod
        def from_messages(messages):
            assert messages == [("human", "{prompt}")]
            return OfflinePrompt()

        def __or__(self, client):
            return client

    def _install_offline_llm(invoke_llm):
        monkeypatch.setattr(llm_settings, "read_secret", lambda _name: None)
        monkeypatch.setitem(
            sys.modules,
            "langchain_core.prompts",
            SimpleNamespace(ChatPromptTemplate=OfflinePrompt),
        )
        monkeypatch.setattr(
            "pa_core.llm.create_llm", lambda _config: SimpleNamespace(invoke=invoke_llm)
        )

    invocations = []

    def fail_invocation(payload):
        invocations.append(payload)
        raise RuntimeError("Offline provider invocation failed")

    _install_offline_llm(fail_invocation)
    app = _offline_wizard_app(monkeypatch)
    app.text_input(key="wizard_config_chat_api_key::openai").input("offline-placeholder")
    app.text_area(key="wizard_config_chat_instruction").input(_CONFIG_CHAT_INSTRUCTION)
    app = app.button(key="wizard_config_chat_preview_btn").click().run(timeout=60)

    assert not app.exception
    assert len(invocations) == 1
    assert app.session_state[_CONFIG_CHAT_PAYLOAD_KEY]["patch"]["set"]["n_simulations"] == 5000
    assert any("llm_fallback_heuristic" in warning.value for warning in app.warning)
    assert socket_connect_guard[0] == []

    parse_invocations = []

    def unparseable_invocation(payload):
        parse_invocations.append(payload)
        return ""

    _install_offline_llm(unparseable_invocation)
    app = _offline_wizard_app(monkeypatch)
    app.text_input(key="wizard_config_chat_api_key::openai").input("offline-placeholder")
    app.text_area(key="wizard_config_chat_instruction").input(_CONFIG_CHAT_INSTRUCTION)
    app = app.button(key="wizard_config_chat_preview_btn").click().run(timeout=60)

    assert not app.exception
    assert len(parse_invocations) == 1
    assert app.session_state[_CONFIG_CHAT_PAYLOAD_KEY]["patch"]["set"]["n_simulations"] == 5000
    assert any("llm_fallback_heuristic" in warning.value for warning in app.warning)
    assert socket_connect_guard[0] == []

    import pa_core.llm.config_patch_chain as config_patch_chain_module

    original_record_fleet_event = config_patch_chain_module.record_fleet_event

    def fail_fleet_record(context, *, path=None):
        raise RuntimeError("telemetry unavailable")

    parse_invocations.clear()
    monkeypatch.setattr(config_patch_chain_module, "record_fleet_event", fail_fleet_record)
    _install_offline_llm(unparseable_invocation)
    app = _offline_wizard_app(monkeypatch)
    app.text_input(key="wizard_config_chat_api_key::openai").input("offline-placeholder")
    app.text_area(key="wizard_config_chat_instruction").input(_CONFIG_CHAT_INSTRUCTION)
    app = app.button(key="wizard_config_chat_preview_btn").click().run(timeout=60)

    assert not app.exception
    assert len(parse_invocations) == 1
    assert app.session_state[_CONFIG_CHAT_PAYLOAD_KEY]["patch"]["set"]["n_simulations"] == 5000
    assert any("llm_fallback_heuristic" in warning.value for warning in app.warning)
    monkeypatch.setattr(
        config_patch_chain_module, "record_fleet_event", original_record_fleet_event
    )
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    ("apply_button_key", "success_message"),
    [
        ("wizard_config_chat_apply", "Config changes applied."),
        ("wizard_config_chat_apply_validate", "Config changes applied and validated."),
    ],
    ids=["apply", "apply-validate"],
)
def test_config_chat_real_page_preview_apply_revert(
    monkeypatch, socket_connect_guard, apply_button_key: str, success_message: str
) -> None:
    """Preview, rerun, apply, and revert on the real Wizard page (issue #2557).

    Deliberate-break check: giving the Preview button the payload key
    ``wizard_config_chat_preview`` again makes Streamlit reject the payload write,
    so this test fails on ``app.exception`` / the missing mapping preview.
    """
    app = _offline_wizard_app(monkeypatch)
    config_before = deepcopy(app.session_state["wizard_config"])
    assert config_before.n_simulations == 100

    app.text_area(key="wizard_config_chat_instruction").set_value(_CONFIG_CHAT_INSTRUCTION)
    # Locate by label so a key regression surfaces as the payload collision, not a lookup miss.
    preview_button = next(button for button in app.button if button.label == "Preview")
    app = preview_button.click().run(timeout=60)
    assert not app.exception
    preview = deepcopy(app.session_state[_CONFIG_CHAT_PAYLOAD_KEY])
    assert isinstance(preview, dict)
    assert preview["patch"]["set"]["n_simulations"] == 5000
    unified_diff = preview["unified_diff"].rstrip()
    diff_lines = unified_diff.splitlines()
    assert "-n_simulations: 100" in diff_lines
    assert "+n_simulations: 5000" in diff_lines
    assert unified_diff in [block.value for block in app.code]
    assert app.session_state["wizard_config"] == config_before

    app = app.run(timeout=60)
    assert not app.exception
    assert app.session_state[_CONFIG_CHAT_PAYLOAD_KEY] == preview
    assert unified_diff in [block.value for block in app.code]
    assert app.session_state["wizard_config"] == config_before

    app = app.button(key=apply_button_key).click().run(timeout=60)
    assert not app.exception
    assert success_message in [message.value for message in app.success]
    assert app.session_state["wizard_config"].n_simulations == 5000

    app = app.button(key="wizard_config_chat_revert").click().run(timeout=60)
    assert not app.exception
    assert app.session_state["wizard_config"] == config_before
    assert _CONFIG_CHAT_PAYLOAD_KEY not in app.session_state
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(("requested_count", "applied_count"), [(10_000, 10_000), (10_001, 100)])
def test_config_chat_real_page_apply_simulation_limit(
    monkeypatch, socket_connect_guard, requested_count: int, applied_count: int
) -> None:
    app = _offline_wizard_app(monkeypatch)
    app.session_state[_CONFIG_CHAT_PAYLOAD_KEY] = {
        "patch": {"set": {"n_simulations": requested_count}},
    }

    app = app.button(key="wizard_config_chat_apply").click().run(timeout=60)

    assert not app.exception
    assert app.session_state["wizard_config"].n_simulations == applied_count
    simulation_input = next(
        widget for widget in app.number_input if widget.label == "Number of Simulations"
    )
    assert simulation_input.value == applied_count
    if requested_count == applied_count:
        assert any("Config changes applied" in str(message.value) for message in app.success)
    else:
        assert any(
            "n_simulations must be at most 10,000" in str(error.value) for error in app.error
        )
    assert socket_connect_guard[0] == []


def test_config_chat_real_page_apply_validate_rejects_invalid_patch(
    monkeypatch, socket_connect_guard
) -> None:
    """Apply+Validate on the real Wizard page must reject a patch that fails validation."""
    app = _offline_wizard_app(monkeypatch, step=2)
    config_before = deepcopy(app.session_state["wizard_config"])
    widget_keys = (
        "wizard_total_fund_capital",
        "wizard_external_pa_capital",
        "wizard_active_ext_capital",
        "wizard_internal_pa_capital",
        "wizard_w_beta_h",
        "wizard_theta_extpa",
        "wizard_active_share",
    )
    widgets_before = {key: app.session_state[key] for key in widget_keys}

    app.session_state[_CONFIG_CHAT_PAYLOAD_KEY] = {
        "patch": {
            # The invalid correlation must also prevent the valid changes from taking effect.
            "set": {
                "n_simulations": 5000,
                "total_fund_capital": widgets_before["wizard_total_fund_capital"] + 100.0,
                "rho_h_e": 5.0,
            },
            "merge": {},
            "remove": [],
        },
        "summary": "Synthetic invalid patch.",
    }
    app = app.button(key="wizard_config_chat_apply_validate").click().run(timeout=60)
    assert not app.exception
    assert any("Validation failed" in str(error.value) for error in app.error)

    assert app.session_state["wizard_config"] == config_before
    assert {key: app.session_state[key] for key in widget_keys} == widgets_before
    assert socket_connect_guard[0] == []


def test_config_chat_preview_through_wizard_builder_carries_trace_url(
    monkeypatch, fake_langsmith_run, socket_connect_guard
) -> None:
    class Prompt:
        @staticmethod
        def from_messages(messages):
            return Prompt()

        def __or__(self, client):
            return client

    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=Prompt)
    )

    recorded = []
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", recorded.append)

    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        config.n_simulations = 1000
        st.session_state["wizard_config"] = config
        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = "openai"
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::openai"] = "synthetic-openai"

        def _invoke_stub(_payload):
            assert fake_langsmith_run.active is fake_langsmith_run.run
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "patch": {"set": {"n_simulations": 5000}},
                        "summary": "Increase simulations to 5000.",
                        "risk_flags": [],
                    }
                )
            )

        module["_build_config_chat_llm_invoke"].__globals__["create_llm"] = (
            lambda _provider_config: SimpleNamespace(invoke=_invoke_stub)
        )

        preview = module["_preview_config_chat_instruction"](_CONFIG_CHAT_INSTRUCTION)

        assert preview["trace_url"] == fake_langsmith_run.run.url
        assert preview["patch"]["set"]["n_simulations"] == 5000
        assert preview["summary"] == "Increase simulations to 5000."
        assert len(recorded) == 1
        assert recorded[0].trace_id == fake_langsmith_run.run.id
        assert recorded[0].trace_url == fake_langsmith_run.run.url
        assert fake_langsmith_run.active is None
        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


def test_config_chat_missing_key_and_construction_failed_notices(
    monkeypatch, socket_connect_guard
) -> None:
    """With langchain available, missing keys and failed client builds surface distinct notices."""
    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=object)
    )
    monkeypatch.setattr(llm_settings, "read_secret", lambda _name: None)
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        config.n_simulations = 1000
        st.session_state["wizard_config"] = config

        # 1. Missing key -> missing_key flag + key notice, no network or create_llm calls.
        created: list[Any] = []
        module["_build_config_chat_llm_invoke"].__globals__["create_llm"] = created.append
        preview = module["_preview_config_chat_instruction"](_CONFIG_CHAT_INSTRUCTION)
        assert created == []
        assert preview["patch"]["set"]["n_simulations"] == 5000
        assert "missing_key" in preview["risk_flags"]
        assert "missing_extra" not in preview["risk_flags"]
        assert preview["install_notice"] is None
        assert preview["llm_notice"] == module["_CONFIG_CHAT_MISSING_KEY_NOTICE"]

        panel_fake = _ConfigChatPanelFakeStreamlit(
            button_values={"wizard_config_chat_preview_btn": True},
            session_state={"wizard_config_chat_instruction": _CONFIG_CHAT_INSTRUCTION},
        )
        monkeypatch.setattr(config_chat_module, "st", panel_fake)
        config_chat_module.render_config_chat_panel(
            on_preview=module["_preview_config_chat_instruction"],
            key_prefix="wizard",
        )
        assert any(
            kind == "info" and module["_CONFIG_CHAT_MISSING_KEY_NOTICE"] in message
            for kind, message in panel_fake.messages
        )
        assert any(
            kind == "warning" and "missing_key" in message for kind, message in panel_fake.messages
        )

        # 2. Client construction failure -> llm_unavailable flag + static notice, never leaks exc.
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::openai"] = "synthetic-fail-key"

        def _fail_create(_config: Any) -> Any:
            raise RuntimeError("provider rejected synthetic-fail-key")

        module["_build_config_chat_llm_invoke"].__globals__["create_llm"] = _fail_create
        failed_preview = module["_preview_config_chat_instruction"](_CONFIG_CHAT_INSTRUCTION)
        assert "llm_unavailable" in failed_preview["risk_flags"]
        assert failed_preview["install_notice"] is None
        assert failed_preview["llm_notice"] == module["_CONFIG_CHAT_UNAVAILABLE_NOTICE"]
        serialized_failed = repr(failed_preview)
        assert "synthetic-fail-key" not in serialized_failed
        assert "provider rejected" not in serialized_failed
        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


def test_wizard_config_chat_apptest_provider_isolation_and_secret_free_outputs(
    monkeypatch, socket_connect_guard, tmp_path
) -> None:
    """AppTest exercises Config Chat LLM Settings widgets, provider switching, and secret hygiene."""
    from streamlit.testing.v1 import AppTest

    import pa_core.llm as pa_llm

    class _FakePrompt:
        @staticmethod
        def from_messages(_messages: Any) -> "_FakePrompt":
            return _FakePrompt()

        def __or__(self, client: Any) -> Any:
            return client

    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    ambient_key = "synthetic-wizard-ambient-key"
    env = {
        "PA_LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": ambient_key,
        "PA_LLM_MODEL": "ambient-wizard-model",
        "PA_LLM_BASE_URL": (
            "https://synthetic-user@wizard.example.invalid/synthetic-path?q=synthetic-query"
        ),
    }
    monkeypatch.setattr(st, "secrets", {})
    for name in ("PA_STREAMLIT_API_KEY", "CLAUDE_API_STRANSKE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LANGSMITH_API_KEY", "synthetic-tracing-key")
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_enabled", lambda: False)
    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=_FakePrompt)
    )

    captured_configs: list[Any] = []
    downloads: list[str] = []
    events: list[str] = []
    original_text = st.text
    original_warning = st.warning
    original_button = st.button

    def _record_notice(body, *args, **kwargs):
        if "LangSmith tracing:" in body:
            events.append("notice")
        return original_text(body, *args, **kwargs)

    def _record_policy_warning(body, *args, **kwargs):
        if "no-train" in body and "redaction" in body:
            events.append("policy warning")
        return original_warning(body, *args, **kwargs)

    def _record_preview_button(label, *args, **kwargs):
        if kwargs.get("key") == "wizard_config_chat_preview_btn":
            events.append("preview button")
        return original_button(label, *args, **kwargs)

    def _recording_create_llm(provider_config: Any) -> Any:
        events.append("client")
        captured_configs.append(provider_config)

        def invoke(_prompt):
            events.append("invoke")
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "patch": {"set": {"n_simulations": 5000}},
                        "summary": f"Provider {provider_config.provider_name} patch accepted.",
                        "risk_flags": [],
                    }
                )
            )

        return SimpleNamespace(invoke=invoke)

    def _capture_download_button(label: str, data: Any, *args: Any, **kwargs: Any) -> bool:
        downloads.append(str(data))
        return False

    monkeypatch.setattr(pa_llm, "create_llm", _recording_create_llm)
    monkeypatch.setattr(st, "download_button", _capture_download_button)
    monkeypatch.setattr(st, "text", _record_notice)
    monkeypatch.setattr(st, "warning", _record_policy_warning)
    monkeypatch.setattr(st, "button", _record_preview_button)

    openai_key = "synthetic-wizard-openai-key"
    anthropic_key = "synthetic-wizard-anthropic-key"
    azure_key = "synthetic-wizard-azure-key"
    all_keys = (ambient_key, openai_key, anthropic_key, azure_key)

    app = AppTest.from_file(_WIZARD_PAGE_PATH)
    app.session_state["wizard_step"] = 5
    app.session_state["wizard_config"] = get_default_config(AnalysisMode.RETURNS)
    app = app.run(timeout=60)
    assert not app.exception
    notice_events = ["notice", "policy warning"]
    assert sorted(events[:-1]) == notice_events
    assert events[-1] == "preview button"
    assert captured_configs == []
    assert (
        not {"LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2", "LANGSMITH_TRACING"} & os.environ.keys()
    )
    assert os.environ.get("LANGSMITH_API_KEY") == "synthetic-tracing-key"

    def assert_notice(provider, model, endpoint):
        notice = next(item for item in app.sidebar.text if "LangSmith tracing:" in item.value)
        warning = next(
            item
            for item in app.sidebar.warning
            if "no-train" in item.value and "redaction" in item.value
        )
        preview_button = app.sidebar.button(key="wizard_config_chat_preview_btn")
        sidebar_order = list(app.sidebar)
        assert sidebar_order.index(notice) < sidebar_order.index(preview_button)
        assert sidebar_order.index(warning) < sidebar_order.index(preview_button)
        assert "synthetic-" not in notice.value
        assert "synthetic-" not in warning.value
        assert notice.value.splitlines() == [
            f"Provider: {provider}",
            f"Model: {model}",
            f"Endpoint: {endpoint}",
            "LangSmith tracing: configured",
        ]

    assert_notice("openai", "ambient-wizard-model", "https://wizard.example.invalid")

    def submit_preview(*, invokes_client=True):
        events.clear()
        result = app.button(key="wizard_config_chat_preview_btn").click().run(timeout=60)
        assert not result.exception
        shown, calls = events[: len(notice_events)], events[len(notice_events) :]
        assert sorted(shown) == notice_events
        assert calls == (
            ["preview button", "client", "invoke"] if invokes_client else ["preview button"]
        )
        return result

    # Submit with the ambient key and model while both widgets are empty.
    assert app.text_input(key="wizard_config_chat_api_key::openai").value == ""
    assert app.text_input(key="wizard_config_chat_model").value == ""
    app.text_area(key="wizard_config_chat_instruction").input(_CONFIG_CHAT_INSTRUCTION).run(
        timeout=60
    )
    app = submit_preview()
    assert_notice("openai", "ambient-wizard-model", "https://wizard.example.invalid")
    assert len(captured_configs) == 1
    assert captured_configs[-1].provider_name == "openai"
    assert captured_configs[-1].model_name == env["PA_LLM_MODEL"]
    assert captured_configs[-1].credentials["api_key"] == ambient_key
    assert captured_configs[-1].client_kwargs["base_url"] == env["PA_LLM_BASE_URL"]
    monkeypatch.delenv("PA_LLM_BASE_URL")
    assert "azure_endpoint" not in captured_configs[-1].credentials
    assert "api_version" not in captured_configs[-1].credentials
    app.text_input(key="wizard_config_chat_model").input("gpt-4o-mini").run(timeout=60)
    app.text_input(key="wizard_config_chat_api_key::openai").input(openai_key).run(timeout=60)

    # Apply preview so a history snapshot is recorded.
    app = app.button(key="wizard_config_chat_apply").click().run(timeout=60)
    assert not app.exception
    assert len(app.session_state["wizard_config_chat_history"]) == 1

    # Switch to Anthropic: OpenAI key must not carry over or reach create_llm.
    monkeypatch.delenv("ANTHROPIC_API_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://anthropic.example.invalid/synthetic-path")
    app = app.selectbox(key="wizard_config_chat_provider").select("anthropic").run(timeout=60)
    assert not app.exception
    assert_notice("anthropic", "gpt-4o-mini", "https://anthropic.example.invalid")
    assert app.text_input(key="wizard_config_chat_api_key::anthropic").value == ""

    env_before_preview = dict(os.environ)
    app = submit_preview(invokes_client=False)
    changed_tracing_vars = [
        name
        for name in sorted(env_before_preview.keys() | os.environ.keys())
        if name.startswith(("LANGSMITH_", "LANGCHAIN_"))
        and env_before_preview.get(name) != os.environ.get(name)
    ]
    assert not changed_tracing_vars
    assert len(captured_configs) == 1
    missing_key_preview = app.session_state["wizard_config_chat_preview"]
    assert "missing_key" in missing_key_preview["risk_flags"]
    assert missing_key_preview["llm_notice"]
    assert missing_key_preview["patch"]["set"]["n_simulations"] == 5000
    assert any("API key" in item.value for item in app.info)

    # Changing the SDK endpoint is visible before the next preview is submitted.
    monkeypatch.setenv(
        "ANTHROPIC_BASE_URL", "https://updated-anthropic.example.invalid/synthetic-path"
    )
    app = (
        app.text_input(key="wizard_config_chat_api_key::anthropic")
        .input(anthropic_key)
        .run(timeout=60)
    )
    assert_notice("anthropic", "gpt-4o-mini", "https://updated-anthropic.example.invalid")
    assert len(captured_configs) == 1
    app = submit_preview()
    assert len(captured_configs) == 2
    assert captured_configs[-1].provider_name == "anthropic"
    assert captured_configs[-1].credentials["api_key"] == anthropic_key
    assert "azure_endpoint" not in captured_configs[-1].credentials

    # Switch to Azure OpenAI: Azure endpoint and API version inputs appear and are forwarded.
    app = app.selectbox(key="wizard_config_chat_provider").select("azure_openai").run(timeout=60)
    assert not app.exception
    app.text_input(key="wizard_config_chat_api_key::azure_openai").input(azure_key).run(timeout=60)
    azure_endpoint = "https://wizard-azure.example.invalid/synthetic-path#synthetic-fragment"
    app.text_input(key="wizard_config_chat_base_url").input(azure_endpoint).run(timeout=60)
    app.text_input(key="wizard_config_chat_api_version").input("2025-01-01").run(timeout=60)
    assert_notice("azure_openai", "gpt-4o-mini", "https://wizard-azure.example.invalid")
    azure_endpoint = (
        "https://synthetic-user@updated-azure.example.invalid/synthetic-path?q=synthetic-query"
    )
    events.clear()
    app = app.text_input(key="wizard_config_chat_base_url").input(azure_endpoint).run(timeout=60)
    assert not app.exception
    assert_notice("azure_openai", "gpt-4o-mini", "https://updated-azure.example.invalid")
    assert sorted(events[:-1]) == notice_events
    assert events[-1] == "preview button"
    assert len(captured_configs) == 2
    app = submit_preview()
    assert len(captured_configs) == 3
    assert captured_configs[-1].provider_name == "azure_openai"
    assert captured_configs[-1].credentials["api_key"] == azure_key
    assert captured_configs[-1].credentials["azure_endpoint"] == azure_endpoint
    assert captured_configs[-1].credentials["api_version"] == "2025-01-01"

    # Switch back to OpenAI: saved OpenAI override returns, Azure fields disappear and are not sent.
    app = app.selectbox(key="wizard_config_chat_provider").select("openai").run(timeout=60)
    assert not app.exception
    assert app.text_input(key="wizard_config_chat_api_key::openai").value == openai_key
    assert not any(widget.key == "wizard_config_chat_base_url" for widget in app.text_input)
    assert not any(widget.key == "wizard_config_chat_api_version" for widget in app.text_input)
    app = submit_preview()
    assert len(captured_configs) == 4
    assert captured_configs[-1].provider_name == "openai"
    assert captured_configs[-1].credentials["api_key"] == openai_key
    assert "azure_endpoint" not in captured_configs[-1].credentials
    assert "api_version" not in captured_configs[-1].credentials
    assert "base_url" not in captured_configs[-1].client_kwargs

    # Switch back to Azure OpenAI (Azure -> OpenAI -> Azure round trip): saved Azure key,
    # endpoint, and API version must be restored without re-entry and forwarded to create_llm.
    app = app.selectbox(key="wizard_config_chat_provider").select("azure_openai").run(timeout=60)
    assert not app.exception
    assert app.text_input(key="wizard_config_chat_api_key::azure_openai").value == azure_key
    assert app.text_input(key="wizard_config_chat_base_url").value == azure_endpoint
    assert app.text_input(key="wizard_config_chat_api_version").value == "2025-01-01"
    app = submit_preview()
    assert len(captured_configs) == 5
    assert captured_configs[-1].provider_name == "azure_openai"
    assert captured_configs[-1].credentials["api_key"] == azure_key
    assert captured_configs[-1].credentials["azure_endpoint"] == azure_endpoint
    assert captured_configs[-1].credentials["api_version"] == "2025-01-01"

    # Trigger Wizard YAML download and assert no entered key appears in any persisted/exported sink.
    download_trigger = next(btn for btn in app.button if btn.label == "💾 Download YAML")
    app = download_trigger.click().run(timeout=60)
    assert not app.exception
    assert downloads, "expected Download YAML button to emit a configuration download"

    fleet_text = fleet_path.read_text(encoding="utf-8")
    assert fleet_text.strip(), "expected run_config_patch_chain to write fleet NDJSON records"
    preview_text = repr(app.session_state["wizard_config_chat_preview"])
    history_text = repr(app.session_state["wizard_config_chat_history"])
    rendered_text = "\n".join(
        item.value
        for group in (
            app.info,
            app.warning,
            app.error,
            app.markdown,
            app.code,
            app.caption,
            app.text,
        )
        for item in group
    )
    download_text = "\n".join(downloads)
    for secret in all_keys:
        assert secret not in preview_text
        assert secret not in history_text
        assert secret not in fleet_text
        assert secret not in download_text
        assert secret not in rendered_text

    assert socket_connect_guard[0] == []


_SMOKE_PROVIDER_SUMMARY = "Increase simulations to 5000."
_SMOKE_PATCH_JSON = json.dumps(
    {
        "patch": {"set": dict(CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET)},
        "summary": _SMOKE_PROVIDER_SUMMARY,
        "risk_flags": [],
    }
)
_MIXED_THINKING_AND_SMOKE_BLOCKS: list[dict[str, str]] = [
    {"type": "thinking", "thinking": "A scalar replacement for n_simulations is needed."},
    {"type": "text", "text": _SMOKE_PATCH_JSON},
]
_THINKING_ONLY_BLOCKS: list[dict[str, str]] = [
    {
        "type": "thinking",
        "thinking": f"Considering {_SMOKE_PATCH_JSON} without emitting an answer.",
    }
]


def _install_recording_wizard_client(
    module: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    reply_content: Any,
    response_mode: str,
) -> tuple[list[Any], list[tuple[tuple[str, str], ...]], list[str]]:
    """Wire a network-free recording LLM client into the Wizard invoke builder."""
    recorded_configs: list[Any] = []
    specs_seen: list[tuple[tuple[str, str], ...]] = []
    recorded_prompts: list[str] = []

    if response_mode == "ai_message":
        pytest.importorskip("langchain_core")
        from langchain_core.messages import AIMessage
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnableLambda

        original_from_messages = ChatPromptTemplate.from_messages

        def _spy_from_messages(messages: Any) -> Any:
            specs_seen.append(tuple((str(role), str(template)) for role, template in messages))
            return original_from_messages(messages)

        monkeypatch.setattr(ChatPromptTemplate, "from_messages", _spy_from_messages)

        def _invoke_runnable(prompt_value: Any) -> Any:
            recorded_prompts.append(str(prompt_value))
            return AIMessage(content=deepcopy(reply_content))

        def _recording_create_llm(provider_config: Any) -> Any:
            recorded_configs.append(provider_config)
            return RunnableLambda(_invoke_runnable)

    else:

        class _RecordingPrompt:
            @staticmethod
            def from_messages(messages: Any) -> "_RecordingPrompt":
                specs_seen.append(tuple((str(role), str(template)) for role, template in messages))
                return _RecordingPrompt()

            def __or__(self, client: Any) -> Any:
                return client

        monkeypatch.setitem(
            sys.modules,
            "langchain_core.prompts",
            SimpleNamespace(ChatPromptTemplate=_RecordingPrompt),
        )

        def _invoke_stub(payload: Any) -> Any:
            prompt_text = payload["prompt"] if isinstance(payload, dict) else str(payload)
            recorded_prompts.append(str(prompt_text))
            return SimpleNamespace(content=deepcopy(reply_content))

        def _recording_create_llm(provider_config: Any) -> Any:
            recorded_configs.append(provider_config)
            return SimpleNamespace(invoke=_invoke_stub)

    module["_build_config_chat_llm_invoke"].__globals__["create_llm"] = _recording_create_llm
    return recorded_configs, specs_seen, recorded_prompts


@pytest.mark.parametrize(
    "instruction",
    [
        CONFIG_CHAT_SMOKE_INSTRUCTION,
        "Set the trial count to five thousand",
    ],
    ids=["smoke-instruction", "non-regex-wording"],
)
@pytest.mark.parametrize("response_mode", ["ai_message", "content_blocks_stub"])
def test_wizard_preview_extracts_mixed_thinking_and_text_reply_without_network(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    socket_connect_guard,
    instruction: str,
    response_mode: str,
) -> None:
    """Mixed thinking/text replies yield the exact provider patch without mutating live config."""
    disable_langsmith_sdk_tracing(monkeypatch, request)
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_enabled", lambda: False)
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", lambda _event: None)
    monkeypatch.setattr(llm_settings, "read_secret", lambda _name: None)

    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        config.n_simulations = 1000
        config_before = deepcopy(config)
        st.session_state["wizard_config"] = config
        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = "anthropic"
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::anthropic"] = (
            "synthetic-anthropic-key"
        )

        recorded_configs, specs_seen, recorded_prompts = _install_recording_wizard_client(
            module,
            monkeypatch,
            reply_content=_MIXED_THINKING_AND_SMOKE_BLOCKS,
            response_mode=response_mode,
        )

        preview = module["_preview_config_chat_instruction"](instruction)

        assert len(recorded_configs) == 1
        assert recorded_configs[0].provider_name == "anthropic"
        assert specs_seen == [LLM_USER_PROMPT_MESSAGE_SPEC]
        assert len(recorded_prompts) == 1
        assert instruction in recorded_prompts[0]

        assert preview["patch"] == {
            "set": dict(CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET),
            "merge": {},
            "remove": [],
        }
        assert preview["summary"] == _SMOKE_PROVIDER_SUMMARY
        assert preview["risk_flags"] == []
        assert preview["install_notice"] is None
        assert preview["llm_notice"] is None
        assert "-n_simulations: 1000" in preview["unified_diff"]
        assert "+n_simulations: 5000" in preview["unified_diff"]
        assert st.session_state["wizard_config"] == config_before
        assert st.session_state["wizard_config"].n_simulations == 1000

        chain_result = module["_run_config_chat_instruction"](instruction, config=config)
        assert_exact_provider_config_chat_patch(chain_result)
        assert chain_result.summary == _SMOKE_PROVIDER_SUMMARY
        assert chain_result.risk_flags == []
        assert st.session_state["wizard_config"] == config_before
        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


@pytest.mark.parametrize(
    "instruction",
    [
        CONFIG_CHAT_SMOKE_INSTRUCTION,
        "Set the trial count to five thousand",
    ],
    ids=["smoke-instruction", "non-regex-wording"],
)
@pytest.mark.parametrize(
    "reply_content",
    [
        _THINKING_ONLY_BLOCKS,
        [
            {"type": "thinking", "thinking": "Reasoning without answer text."},
            {"type": "text", "text": "   "},
        ],
        "",
    ],
    ids=["thinking-only", "thinking-plus-whitespace", "empty-text"],
)
@pytest.mark.parametrize("response_mode", ["ai_message", "content_blocks_stub"])
def test_wizard_preview_thinking_only_reply_is_not_reported_as_provider_edit(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    socket_connect_guard,
    instruction: str,
    reply_content: Any,
    response_mode: str,
) -> None:
    """Thinking-only and empty-text replies must not count as successful provider edits."""
    disable_langsmith_sdk_tracing(monkeypatch, request)
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_enabled", lambda: False)
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", lambda _event: None)
    monkeypatch.setattr(llm_settings, "read_secret", lambda _name: None)

    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        config = get_default_config(AnalysisMode.RETURNS)
        config.n_simulations = 1000
        config_before = deepcopy(config)
        st.session_state["wizard_config"] = config
        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = "anthropic"
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::anthropic"] = (
            "synthetic-anthropic-key"
        )

        _install_recording_wizard_client(
            module,
            monkeypatch,
            reply_content=reply_content,
            response_mode=response_mode,
        )

        preview = module["_preview_config_chat_instruction"](instruction)
        assert "llm_fallback_heuristic" in preview["risk_flags"]
        assert preview["summary"] != _SMOKE_PROVIDER_SUMMARY
        if instruction == "Set the trial count to five thousand":
            assert preview["patch"]["set"] == {}
            assert "heuristic_noop" in preview["risk_flags"]
        assert st.session_state["wizard_config"] == config_before

        chain_result = module["_run_config_chat_instruction"](instruction, config=config)
        with pytest.raises(AssertionError, match="heuristic"):
            assert_exact_provider_config_chat_patch(chain_result)
        assert st.session_state["wizard_config"] == config_before
        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


@pytest.mark.parametrize("response_mode", ["ai_message", "content_blocks_stub"])
def test_wizard_plain_string_reply_control_matches_mixed_and_preserves_preview_apply_revert(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    socket_connect_guard,
    response_mode: str,
) -> None:
    """Plain-string JSON produces the same patch as thinking+text and keeps preview/apply/revert."""
    disable_langsmith_sdk_tracing(monkeypatch, request)
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_enabled", lambda: False)
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", lambda _event: None)
    monkeypatch.setattr(llm_settings, "read_secret", lambda _name: None)

    instruction = "Set the trial count to five thousand"
    st.session_state.clear()
    try:
        module = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
        _mute_streamlit_ui(module, monkeypatch)

        config = get_default_config(AnalysisMode.RETURNS)
        config.n_simulations = 1000
        config_before = deepcopy(config)
        st.session_state["wizard_config"] = config
        st.session_state[module["_CONFIG_CHAT_PROVIDER_KEY"]] = "anthropic"
        st.session_state[f"{module['_CONFIG_CHAT_API_KEY_KEY']}::anthropic"] = (
            "synthetic-anthropic-key"
        )

        _install_recording_wizard_client(
            module,
            monkeypatch,
            reply_content=_MIXED_THINKING_AND_SMOKE_BLOCKS,
            response_mode=response_mode,
        )
        mixed_preview = module["_preview_config_chat_instruction"](instruction)
        assert st.session_state["wizard_config"] == config_before

        recorded_configs, specs_seen, recorded_prompts = _install_recording_wizard_client(
            module,
            monkeypatch,
            reply_content=_SMOKE_PATCH_JSON,
            response_mode=response_mode,
        )
        plain_preview = module["_preview_config_chat_change"](instruction)

        assert len(recorded_configs) == 1
        assert specs_seen == [LLM_USER_PROMPT_MESSAGE_SPEC]
        assert len(recorded_prompts) == 1
        assert instruction in recorded_prompts[0]

        assert plain_preview["patch"] == mixed_preview["patch"]
        assert plain_preview["patch"] == {
            "set": dict(CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET),
            "merge": {},
            "remove": [],
        }
        assert plain_preview["summary"] == mixed_preview["summary"] == _SMOKE_PROVIDER_SUMMARY
        assert plain_preview["risk_flags"] == mixed_preview["risk_flags"] == []
        assert plain_preview["unified_diff"] == mixed_preview["unified_diff"]
        assert st.session_state[module["_CONFIG_CHAT_PREVIEW_KEY"]] == plain_preview
        assert st.session_state["wizard_config"] == config_before

        applied, apply_message = module["_apply_preview_patch"](validate_first=True)
        assert applied is True
        assert apply_message == "Config changes applied and validated."
        assert st.session_state["wizard_config"].n_simulations == 5000

        reverted, revert_message = module["_revert_config_chat_change"]()
        assert reverted is True
        assert revert_message == "Reverted to previous config snapshot."
        assert st.session_state["wizard_config"] == config_before
        assert st.session_state["wizard_config"].n_simulations == 1000
        assert module["_CONFIG_CHAT_PREVIEW_KEY"] not in st.session_state
        assert socket_connect_guard[0] == []
    finally:
        st.session_state.clear()


def test_config_chat_real_page_thinking_and_plain_replies_without_network(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    socket_connect_guard,
) -> None:
    """Exercise mixed, plain-text, and thinking-only AIMessage replies on the real Wizard page."""
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    disable_langsmith_sdk_tracing(monkeypatch, request)
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_enabled", lambda: False)
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", lambda _event: None)
    monkeypatch.setattr(llm_settings, "read_secret", lambda _name: None)

    reply_state: dict[str, Any] = {"content": deepcopy(_MIXED_THINKING_AND_SMOKE_BLOCKS)}
    recorded_configs: list[Any] = []
    recorded_prompts: list[str] = []

    def _recording_create_llm(provider_config: Any) -> Any:
        recorded_configs.append(provider_config)
        return RunnableLambda(
            lambda prompt_value: (
                recorded_prompts.append(str(prompt_value)),
                AIMessage(content=deepcopy(reply_state["content"])),
            )[1]
        )

    monkeypatch.setattr("pa_core.llm.create_llm", _recording_create_llm)

    non_regex_instruction = "Set the trial count to five thousand"
    app = _offline_wizard_app(monkeypatch)
    config_before = deepcopy(app.session_state["wizard_config"])
    assert config_before.n_simulations == 100

    app = app.selectbox(key="wizard_config_chat_provider").select("anthropic").run(timeout=60)
    app.text_input(key="wizard_config_chat_api_key::anthropic").input("synthetic-anthropic-key")
    app.text_area(key="wizard_config_chat_instruction").set_value(non_regex_instruction)

    # 1. Mixed thinking + smoke patch text reply on non-regex wording.
    app = app.button(key="wizard_config_chat_preview_btn").click().run(timeout=60)
    assert not app.exception
    mixed_preview = deepcopy(app.session_state[_CONFIG_CHAT_PAYLOAD_KEY])
    assert mixed_preview["patch"] == {
        "set": dict(CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET),
        "merge": {},
        "remove": [],
    }
    assert mixed_preview["summary"] == _SMOKE_PROVIDER_SUMMARY
    assert mixed_preview["risk_flags"] == []
    assert any(_SMOKE_PROVIDER_SUMMARY in item.value for item in app.markdown)
    assert not any("llm_fallback_heuristic" in item.value for item in app.warning)
    assert app.session_state["wizard_config"] == config_before

    # Apply and revert still work cleanly on the real page.
    app = app.button(key="wizard_config_chat_apply_validate").click().run(timeout=60)
    assert not app.exception
    assert app.session_state["wizard_config"].n_simulations == 5000

    app = app.button(key="wizard_config_chat_revert").click().run(timeout=60)
    assert not app.exception
    assert app.session_state["wizard_config"] == config_before

    # 2. Plain-text reply with identical JSON produces the exact same patch and diff.
    reply_state["content"] = _SMOKE_PATCH_JSON
    app = app.button(key="wizard_config_chat_preview_btn").click().run(timeout=60)
    assert not app.exception
    plain_preview = deepcopy(app.session_state[_CONFIG_CHAT_PAYLOAD_KEY])
    assert plain_preview["patch"] == mixed_preview["patch"]
    assert plain_preview["summary"] == mixed_preview["summary"] == _SMOKE_PROVIDER_SUMMARY
    assert plain_preview["risk_flags"] == mixed_preview["risk_flags"] == []
    assert plain_preview["unified_diff"] == mixed_preview["unified_diff"]
    assert app.session_state["wizard_config"] == config_before

    # 3. Thinking-only reply is never reported as a successful provider edit.
    reply_state["content"] = deepcopy(_THINKING_ONLY_BLOCKS)
    app = app.button(key="wizard_config_chat_preview_btn").click().run(timeout=60)
    assert not app.exception
    thinking_only_preview = deepcopy(app.session_state[_CONFIG_CHAT_PAYLOAD_KEY])
    assert "llm_fallback_heuristic" in thinking_only_preview["risk_flags"]
    assert "heuristic_noop" in thinking_only_preview["risk_flags"]
    assert thinking_only_preview["patch"]["set"] == {}
    assert thinking_only_preview["summary"] != _SMOKE_PROVIDER_SUMMARY
    assert any("llm_fallback_heuristic" in item.value for item in app.warning)
    assert not any(_SMOKE_PROVIDER_SUMMARY in item.value for item in app.markdown)
    assert app.session_state["wizard_config"] == config_before

    assert len(recorded_configs) == 3
    assert all(cfg.provider_name == "anthropic" for cfg in recorded_configs)
    assert all(non_regex_instruction in prompt for prompt in recorded_prompts)
    assert socket_connect_guard[0] == []
