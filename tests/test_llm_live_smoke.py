"""Opt-in live LLM smoke tests for dashboard LLM boundaries."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import pytest

from dashboard.components.llm_settings import resolve_llm_provider_config
from pa_core.llm import config_patch_chain
from pa_core.llm.compare_runs import _default_provider_api_key, compare_runs
from pa_core.llm.config_patch_chain import (
    CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
    CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET,
    CONFIG_CHAT_SMOKE_INSTRUCTION,
    ConfigPatchChainResult,
    assert_exact_provider_config_chat_patch,
    build_config_patch_prompt,
    run_config_patch_provider_chain,
)
from pa_core.llm.provider import LLMProviderConfig, create_llm
from pa_core.llm.result_explain import EXPLAIN_RESULTS_DISCLAIMER, explain_results_details


def test_live_llm_smoke_tests_are_opt_in_by_default() -> None:
    """Keep direct file-only pytest invocations from failing with exit code 5."""

    assert True


def _provider_name() -> str:
    return os.environ.get("PA_LLM_PROVIDER", "openai").strip().lower() or "openai"


@pytest.fixture
def live_llm_config() -> tuple[LLMProviderConfig, str]:
    provider_name = _provider_name()
    if os.environ.get("PA_LLM_LIVE") != "1":
        pytest.skip("set PA_LLM_LIVE=1 to run live provider smoke tests")

    api_key = _default_provider_api_key(provider_name)
    if not api_key:
        pytest.skip(f"missing provider key for PA_LLM_PROVIDER={provider_name!r}")

    try:
        config = resolve_llm_provider_config(provider=provider_name, api_key=api_key)
    except ValueError as exc:
        pytest.skip(str(exc))
    return config, api_key


def _string_values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        strings: list[str] = []
        for child in value.values():
            strings.extend(_string_values(child))
        return strings
    if isinstance(value, (list, tuple, set)):
        strings = []
        for child in value:
            strings.extend(_string_values(child))
        return strings
    return []


def _assert_secret_absent(api_key: str, *values: Any) -> None:
    for value in values:
        for text in _string_values(value):
            assert api_key not in text


def _summary_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Agent": ["Core", "Extension", "Total"],
            "monthly_TE": [0.018, 0.021, 0.02],
            "monthly_CVaR": [-0.041, -0.048, -0.044],
            "monthly_BreachProb": [0.08, 0.11, 0.095],
            "stress_delta_te": [0.002, 0.003, 0.0025],
        }
    )


@pytest.mark.slow
@pytest.mark.live_llm
def test_explain_results_live(live_llm_config: tuple[LLMProviderConfig, str]) -> None:
    config, api_key = live_llm_config

    text, trace_url, payload = explain_results_details(
        _summary_frame(),
        manifest=None,
        questions="Summarize the most important risk movement in one concise paragraph.",
        llm_config=config,
        tracing_enabled=False,
    )

    assert text.strip()
    assert text.endswith(EXPLAIN_RESULTS_DISCLAIMER)
    assert "Failed to generate explanation" not in text
    _assert_secret_absent(api_key, text, trace_url, payload)


def _run_cli(output_path: Path, *, previous_manifest: Path | None = None) -> Path:
    cmd = [
        sys.executable,
        "-m",
        "pa_core.cli",
        "--config",
        "config/params_template.yml",
        "--index",
        "data/sp500tr_fred_divyield.csv",
        "--output",
        str(output_path),
    ]
    if previous_manifest is not None:
        cmd.extend(["--prev-manifest", str(previous_manifest)])

    subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    manifest_path = output_path.with_name("manifest.json")
    assert manifest_path.exists()
    return manifest_path


@pytest.mark.slow
@pytest.mark.live_llm
def test_compare_runs_live(tmp_path: Path, live_llm_config: tuple[LLMProviderConfig, str]) -> None:
    config, api_key = live_llm_config
    prior_output = tmp_path / "prior" / "prior.xlsx"
    current_output = tmp_path / "current" / "current.xlsx"
    prior_output.parent.mkdir()
    current_output.parent.mkdir()

    prior_manifest_path = _run_cli(prior_output)
    current_manifest_path = _run_cli(current_output, previous_manifest=prior_manifest_path)

    current_manifest = json.loads(current_manifest_path.read_text())
    current_summary = pd.read_excel(current_output, sheet_name="Summary")

    text, trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest=current_manifest,
        questions="What changed between these two runs?",
        provider_config=config,
    )

    assert text.strip()
    assert payload.status == "success"
    assert payload.error_category is None
    _assert_secret_absent(api_key, text, trace_url, asdict(payload))


def test_weekly_review_verify_the_exact_provider_generated_config_chat_edit_in_the_opt_in_smoke(
    monkeypatch: pytest.MonkeyPatch,
    socket_connect_guard,
) -> None:
    """Run the production callable through each installed provider's request serializer."""
    pytest.importorskip("langchain_openai")
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult
    from langsmith import tracing_context

    attempts, _ = socket_connect_guard
    monkeypatch.setattr(config_patch_chain, "_langsmith_enabled", lambda: False)
    monkeypatch.setattr(config_patch_chain, "record_fleet_event", lambda _event: None)

    prompt = build_config_patch_prompt(
        current_config=CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
        instruction=CONFIG_CHAT_SMOKE_INSTRUCTION,
    )
    providers = ["openai", "azure_openai"]
    if importlib.util.find_spec("langchain_anthropic") is not None:
        providers.append("anthropic")

    def generate(client, messages, *, stop=None, **kwargs) -> ChatResult:
        assert type(client) is client_type
        payload = client._get_request_payload(messages, stop=stop, **kwargs)
        user_content = [
            text
            for message in payload["messages"]
            if message["role"] == "user"
            for text in _string_values(message["content"])
        ]
        assert prompt in user_content, f"{type(client).__name__} payload missing the user prompt"
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=reply))],
        )

    def run_edit(config: LLMProviderConfig) -> ConfigPatchChainResult:
        return run_config_patch_provider_chain(
            current_config=CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
            instruction=CONFIG_CHAT_SMOKE_INSTRUCTION,
            provider_config=config,
        )

    expected_patch = {"set": CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET}
    with tracing_context(enabled=False):
        for provider in providers:
            config = resolve_llm_provider_config(
                provider=provider,
                model="smoke-model",
                api_key="sk-synthetic",
                base_url="https://provider.example.invalid",
                api_version="2024-10-21",
            )
            client_type = type(create_llm(config))
            monkeypatch.setattr(client_type, "_generate", generate)
            reply = json.dumps({"patch": expected_patch, "summary": "Increase simulations."})
            assert_exact_provider_config_chat_patch(run_edit(config))

            reply = ""
            with pytest.raises(ValueError, match="non-empty mapping"):
                run_edit(config)

            reply = json.dumps({"patch": {"set": {"n_simulations": 2500}}})
            with pytest.raises(AssertionError, match="expected normalized patch set"):
                assert_exact_provider_config_chat_patch(run_edit(config))

            reply = json.dumps({"patch": expected_patch, "risk_flags": ["llm_fallback_heuristic"]})
            with pytest.raises(AssertionError, match="heuristic"):
                assert_exact_provider_config_chat_patch(run_edit(config))

    assert attempts == []


@pytest.mark.slow
@pytest.mark.live_llm
def test_config_chat_live(live_llm_config: tuple[LLMProviderConfig, str]) -> None:
    config, api_key = live_llm_config

    result = run_config_patch_provider_chain(
        current_config=CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
        instruction=CONFIG_CHAT_SMOKE_INSTRUCTION,
        provider_config=config,
    )

    assert_exact_provider_config_chat_patch(result)
    _assert_secret_absent(api_key, result.summary, result.trace_url, result.patch.set)
