"""Opt-in live LLM smoke tests for dashboard LLM boundaries."""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import sys
import types
from contextlib import nullcontext
from dataclasses import asdict, replace
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd
import pytest

import pa_core.llm.compare_runs as compare_runs_module
from dashboard.components.llm_settings import default_provider, resolve_llm_provider_config
from pa_core.config import load_config
from pa_core.contracts import (
    SUMMARY_AGENT_COLUMN,
    SUMMARY_BREACH_PROB_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_SHEET_NAME,
    SUMMARY_TE_COLUMN,
    SUMMARY_TOTAL_AGENT_LABEL,
    SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
    PortfolioTotalSelection,
    list_summary_combinations,
    select_portfolio_total,
)
from pa_core.data import load_index_returns
from pa_core.llm import config_patch_chain
from pa_core.llm.compare_runs import CompareRunsPayload, build_metric_catalog, compare_runs
from pa_core.llm.config_patch_chain import (
    CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
    CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET,
    CONFIG_CHAT_SMOKE_INSTRUCTION,
    ConfigPatchChainResult,
    assert_exact_provider_config_chat_patch,
    build_config_patch_prompt,
    run_config_patch_provider_chain,
)
from pa_core.llm.provider import LLMProviderConfig
from pa_core.llm.result_explain import EXPLAIN_RESULTS_DISCLAIMER, explain_results_details
from pa_core.manifest import ManifestWriter
from pa_core.reporting.sweep_excel import consolidate_sweep_summary
from pa_core.reporting.sweep_parameter_match import (
    extract_row_parameters,
    prior_rows_share_parameter_point,
    resolve_sweep_parameter_axes,
)
from pa_core.sweep import SweepRunner

_LIVE_COMPARE_METRIC_COLUMNS: tuple[str, ...] = (
    SUMMARY_TE_COLUMN,
    SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_BREACH_PROB_COLUMN,
)

_OFFLINE_CONFIG_CHAT_REGRESSION = (
    "test_weekly_review_verify_the_exact_provider_generated_config_chat_edit_in_the_opt_in_smoke"
)
_DEFAULT_SMOKE_SUBPROCESS_ENV = "PAEM_DEFAULT_SMOKE_SUBPROCESS"

# Run pytest in a child process with every socket.connect blocked so a mistaken live LLM
# smoke cannot reach a hosted provider during the default smoke-file selection.
_ISSUE_ACCEPTANCE_FOCUSED_SMOKE_CMD = (
    "python -m pytest tests/test_llm_live_smoke.py " f"-k {_OFFLINE_CONFIG_CHAT_REGRESSION}"
)

_DEFAULT_SMOKE_SOCKET_GUARD = """
import socket
import sys

import pytest


def _blocked_connect(self, address):
    raise AssertionError(
        "socket.connect blocked during default LLM smoke selection: "
        f"{address!r}"
    )


socket.socket.connect = _blocked_connect
raise SystemExit(pytest.main(["-q", *sys.argv[1:]]))
""".strip()


def _focused_config_chat_smoke_subprocess_argv(*, quiet: bool) -> list[str]:
    """Argv for the issue acceptance command (see ``_ISSUE_ACCEPTANCE_FOCUSED_SMOKE_CMD``)."""

    smoke_file = Path(__file__).resolve()
    argv = [
        sys.executable,
        "-m",
        "pytest",
        str(smoke_file),
        "-k",
        _OFFLINE_CONFIG_CHAT_REGRESSION,
    ]
    if quiet:
        argv.insert(3, "-q")
    return argv


def test_issue_acceptance_focused_smoke_command_matches_subprocess_argv() -> None:
    """Keep the documented ``pytest -k`` acceptance command aligned with the subprocess argv."""

    repo_root = Path(__file__).resolve().parents[1]
    documented = shlex.split(_ISSUE_ACCEPTANCE_FOCUSED_SMOKE_CMD)
    assert documented[:4] == ["python", "-m", "pytest", "tests/test_llm_live_smoke.py"]
    assert documented[4:6] == ["-k", _OFFLINE_CONFIG_CHAT_REGRESSION]

    argv = _focused_config_chat_smoke_subprocess_argv(quiet=False)
    assert argv == [
        sys.executable,
        "-m",
        "pytest",
        str(repo_root / "tests" / "test_llm_live_smoke.py"),
        "-k",
        _OFFLINE_CONFIG_CHAT_REGRESSION,
    ]


@pytest.fixture(scope="module")
def verify_default_smoke_selection(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Pin the default smoke-file selection: offline regressions only, no live_llm smokes."""

    if os.environ.get(_DEFAULT_SMOKE_SUBPROCESS_ENV) == "1":
        return

    smoke_file = Path(__file__).resolve()
    env = dict(os.environ)
    env.pop("PA_LLM_LIVE", None)
    env.pop("PYTEST_ADDOPTS", None)
    collected = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", str(smoke_file)],
        cwd=smoke_file.parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert collected.returncode == pytest.ExitCode.OK, collected.stdout + collected.stderr
    collected_lines = [line for line in collected.stdout.splitlines() if "::" in line]
    collected_names = {line.split("::", 1)[1].split("[", 1)[0] for line in collected_lines}
    assert "test_live_llm_smoke_tests_are_opt_in_by_default" in collected_names
    assert (
        "test_compare_runs_smoke_selects_unique_bundled_template_point_offline" in collected_names
    )
    assert (
        "test_compare_runs_smoke_omitted_combination_withholds_without_client_call"
        in collected_names
    )
    assert (
        "test_select_compare_runs_smoke_combination_skips_ambiguous_and_rejects_unresolvable"
        in collected_names
    )
    assert any(
        name.startswith(_OFFLINE_CONFIG_CHAT_REGRESSION) for name in collected_names
    ), collected.stdout
    live_tests = {"test_explain_results_live", "test_compare_runs_live", "test_config_chat_live"}
    assert collected_names.isdisjoint(live_tests), collected.stdout
    assert len(collected_lines) == 9, (
        "default smoke selection should collect only the opt-in guard, effective provider "
        "config regression, issue acceptance argv regression, offline Compare Runs "
        "regressions, and offline Config Chat regressions, "
        f"got {collected_lines!r}"
    )

    collected_without_addopts = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "--collect-only",
            "-q",
            str(smoke_file),
        ],
        cwd=smoke_file.parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert collected_without_addopts.returncode == pytest.ExitCode.OK, (
        collected_without_addopts.stdout + collected_without_addopts.stderr
    )
    collected_without_addopts_lines = [
        line for line in collected_without_addopts.stdout.splitlines() if "::" in line
    ]
    assert collected_without_addopts_lines == collected_lines, (
        "overriding addopts must still deselect live_llm smoke tests by default, "
        f"got {collected_without_addopts_lines!r}"
    )

    env_with_provider_credentials = {
        **env,
        _DEFAULT_SMOKE_SUBPROCESS_ENV: "1",
        "PA_LLM_LIVE": "1",
        "PA_LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "smoke-should-not-call-hosted-provider",
    }
    executed = subprocess.run(
        [sys.executable, "-c", _DEFAULT_SMOKE_SOCKET_GUARD, str(smoke_file)],
        cwd=smoke_file.parents[1],
        env=env_with_provider_credentials,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert executed.returncode == pytest.ExitCode.OK, executed.stdout + executed.stderr

    probe = tmp_path_factory.mktemp("socket-guard") / "test_attempted_connection.py"
    probe.write_text(
        """import socket


def test_attempted_connection():
    with socket.socket() as listener, socket.socket() as client:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        client.connect(listener.getsockname())
""",
        encoding="utf-8",
    )
    blocked = subprocess.run(
        [sys.executable, "-c", _DEFAULT_SMOKE_SOCKET_GUARD, str(probe)],
        cwd=smoke_file.parents[1],
        env=env_with_provider_credentials,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert blocked.returncode == pytest.ExitCode.TESTS_FAILED, blocked.stdout + blocked.stderr
    assert "socket.connect blocked during default LLM smoke selection" in blocked.stdout

    env_offline_subprocess = {**env, _DEFAULT_SMOKE_SUBPROCESS_ENV: "1"}
    focused_weekly_review = subprocess.run(
        _focused_config_chat_smoke_subprocess_argv(quiet=False),
        cwd=smoke_file.parents[1],
        env=env_offline_subprocess,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert focused_weekly_review.returncode == pytest.ExitCode.OK, (
        f"{_ISSUE_ACCEPTANCE_FOCUSED_SMOKE_CMD} failed:\n"
        f"{focused_weekly_review.stdout}{focused_weekly_review.stderr}"
    )


@pytest.mark.usefixtures("verify_default_smoke_selection")
def test_live_llm_smoke_tests_are_opt_in_by_default(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    socket_connect_guard,
) -> None:
    monkeypatch.delenv("PA_LLM_LIVE", raising=False)
    monkeypatch.setenv("PA_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")

    with pytest.raises(pytest.skip.Exception, match="set PA_LLM_LIVE=1"):
        request.getfixturevalue("live_llm_config")

    assert socket_connect_guard[0] == []


def resolve_effective_live_smoke_provider_config() -> tuple[LLMProviderConfig, str]:
    """Resolve dashboard LLM settings the same way Explain/Compare smoke tests do."""

    if os.environ.get("PA_LLM_LIVE") != "1":
        pytest.skip("set PA_LLM_LIVE=1 to run live provider smoke tests")

    provider_name = default_provider()
    try:
        config = resolve_llm_provider_config(provider=provider_name)
    except ValueError as exc:
        pytest.skip(str(exc))

    api_key = config.credentials.get("api_key")
    if not isinstance(api_key, str) or not api_key.strip():
        pytest.skip(f"missing provider key for PA_LLM_PROVIDER={provider_name!r}")
    return config, api_key


@pytest.fixture
def live_llm_config() -> tuple[LLMProviderConfig, str]:
    return resolve_effective_live_smoke_provider_config()


@pytest.fixture
def isolate_offline_provider_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep local Streamlit secrets out of tests that supply synthetic settings."""
    import streamlit as st

    monkeypatch.setattr(st, "secrets", {})


@pytest.mark.usefixtures("isolate_offline_provider_settings")
def test_resolve_effective_live_smoke_provider_config_matches_dashboard_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Config Chat live smoke uses the same dashboard provider resolution as Explain/Compare."""

    monkeypatch.delenv("PA_LLM_LIVE", raising=False)
    with pytest.raises(pytest.skip.Exception, match="set PA_LLM_LIVE=1"):
        resolve_effective_live_smoke_provider_config()

    monkeypatch.setenv("PA_LLM_LIVE", "1")
    monkeypatch.setenv("PA_LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    monkeypatch.setenv("PA_LLM_MODEL", "smoke-model")

    config, api_key = resolve_effective_live_smoke_provider_config()
    expected = resolve_llm_provider_config(provider=default_provider())
    assert config.provider_name == expected.provider_name
    assert config.model_name == expected.model_name
    assert config.credentials == expected.credentials
    assert config.client_kwargs == expected.client_kwargs
    assert api_key == expected.credentials.get("api_key")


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


def _row_for_selection(summary_df: pd.DataFrame, selection: PortfolioTotalSelection) -> pd.Series:
    row_or_df = summary_df.loc[selection.row_index]
    if isinstance(row_or_df, pd.DataFrame):
        candidates = row_or_df
        if SUMMARY_AGENT_COLUMN in candidates.columns:
            agent = candidates[SUMMARY_AGENT_COLUMN].astype(str).str.strip().str.lower()
            totals = candidates[(agent == SUMMARY_TOTAL_AGENT_LABEL.lower()).to_numpy()]
            if not totals.empty:
                candidates = totals
        return candidates.iloc[0]
    return row_or_df


def _parameter_scalars_match(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return False
    if isinstance(left, (bool, np.bool_)) or isinstance(right, (bool, np.bool_)):
        return (
            isinstance(left, (bool, np.bool_))
            and isinstance(right, (bool, np.bool_))
            and (bool(left) == bool(right))
        )
    if isinstance(left, (Real, np.number)) and isinstance(right, (Real, np.number)):
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)
    return bool(left == right)


def select_compare_runs_smoke_combination(
    current_summary: pd.DataFrame,
    *,
    current_manifest: Mapping[str, Any] | None = None,
) -> str:
    """Pick a uniquely comparable current Total ``Combination`` label from ``Summary``."""

    candidates = list_summary_combinations(current_summary)
    if not candidates:
        raise ValueError("Summary sheet does not contain any Total combination labels.")

    param_cols, missing_axes = resolve_sweep_parameter_axes(current_summary, current_manifest)
    if missing_axes:
        raise ValueError(
            "Summary sheet is missing declared sweep parameter column(s): "
            f"{', '.join(missing_axes)}."
        )

    current_totals = pd.DataFrame()
    if param_cols and SUMMARY_AGENT_COLUMN in current_summary.columns:
        agent = current_summary[SUMMARY_AGENT_COLUMN].astype(str).str.strip().str.lower()
        current_totals = current_summary[agent == SUMMARY_TOTAL_AGENT_LABEL.lower()]

    for combo in candidates:
        selection = select_portfolio_total(
            current_summary, _LIVE_COMPARE_METRIC_COLUMNS, combination=combo
        )
        if not selection.is_resolved or selection.combination is None or not selection.metrics:
            continue
        if param_cols:
            if selection.row_index is None:
                continue
            params = extract_row_parameters(
                _row_for_selection(current_summary, selection), param_cols
            )
            if any(params[col] is None for col in param_cols):
                continue
            if prior_rows_share_parameter_point(current_totals, param_cols, params):
                continue
        return selection.combination

    raise ValueError("Summary sheet does not contain a uniquely comparable Total combination.")


def _assert_compare_runs_smoke_result(
    *,
    text: str,
    trace_url: str | None,
    payload: CompareRunsPayload,
    expected_combination: str,
    api_key: str,
    current_summary: pd.DataFrame,
    prior_summary: pd.DataFrame,
    current_manifest: Mapping[str, Any] | None = None,
    prior_manifest: Mapping[str, Any] | None = None,
) -> None:
    """Validate that a Compare Runs smoke resolved a matched pair and succeeded."""

    assert text.strip()
    assert payload.status == "success"
    assert payload.error_category is None
    assert payload.withheld_reason is None
    assert payload.combination == expected_combination
    assert payload.prior_combination is not None and payload.prior_combination.strip()
    assert payload.metric_catalog_a
    assert payload.metric_catalog_b
    assert set(payload.metric_catalog_a) == set(payload.metric_catalog_b)
    assert payload.metric_catalog_a == build_metric_catalog(
        current_summary, combination=expected_combination
    )
    assert payload.metric_catalog_b == build_metric_catalog(
        prior_summary, combination=payload.prior_combination
    )

    current_param_cols, current_missing = resolve_sweep_parameter_axes(
        current_summary, current_manifest
    )
    prior_param_cols, prior_missing = resolve_sweep_parameter_axes(prior_summary, prior_manifest)
    assert not current_missing
    assert not prior_missing
    if current_param_cols or prior_param_cols:
        assert current_param_cols == prior_param_cols
        current_selection = select_portfolio_total(
            current_summary, _LIVE_COMPARE_METRIC_COLUMNS, combination=expected_combination
        )
        prior_selection = select_portfolio_total(
            prior_summary, _LIVE_COMPARE_METRIC_COLUMNS, combination=payload.prior_combination
        )
        assert current_selection.is_resolved and current_selection.row_index is not None
        assert prior_selection.is_resolved and prior_selection.row_index is not None
        current_params = extract_row_parameters(
            _row_for_selection(current_summary, current_selection), current_param_cols
        )
        prior_params = extract_row_parameters(
            _row_for_selection(prior_summary, prior_selection), prior_param_cols
        )
        for col in current_param_cols:
            assert _parameter_scalars_match(current_params[col], prior_params[col]), (
                f"Matched prior point {payload.prior_combination!r} disagreed on {col!r}: "
                f"current={current_params[col]!r}, prior={prior_params[col]!r}"
            )

    _assert_secret_absent(api_key, text, trace_url, asdict(payload))


def _install_fake_compare_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reply: str,
) -> tuple[list[LLMProviderConfig], list[Any]]:
    """Wire a deterministic offline fake LLM client behind ``compare_runs``."""

    created_configs: list[LLMProviderConfig] = []
    invocations: list[Any] = []

    class _FakeResponse:
        def __init__(self, content: str) -> None:
            self.content = content

    class _FakeClient:
        def invoke(self, prompt_value: Any) -> _FakeResponse:
            invocations.append(prompt_value)
            return _FakeResponse(reply)

    class _FakeChain:
        def __init__(self, messages: Any, llm: Any) -> None:
            self._messages = messages
            self._llm = llm

        def invoke(self, values: Mapping[str, Any]) -> Any:
            rendered = [(role, template.format(**values)) for role, template in self._messages]
            return self._llm.invoke(rendered)

    class _FakePromptTemplate:
        def __init__(self, messages: Any) -> None:
            self._messages = messages

        def __or__(self, llm: Any) -> _FakeChain:
            return _FakeChain(self._messages, llm)

    class _FakeChatPromptTemplate:
        @staticmethod
        def from_messages(messages: Any) -> _FakePromptTemplate:
            assert messages == [("human", "{prompt}")]
            return _FakePromptTemplate(messages)

    fake_prompts = types.ModuleType("langchain_core.prompts")
    fake_prompts.ChatPromptTemplate = _FakeChatPromptTemplate  # type: ignore[attr-defined]
    fake_langchain_core = types.ModuleType("langchain_core")
    fake_langchain_core.prompts = fake_prompts  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langchain_core", fake_langchain_core)
    monkeypatch.setitem(sys.modules, "langchain_core.prompts", fake_prompts)

    def _fake_create_llm(config: LLMProviderConfig) -> _FakeClient:
        created_configs.append(config)
        return _FakeClient()

    monkeypatch.setattr("pa_core.llm.provider.create_llm", _fake_create_llm)
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **_kwargs: nullcontext()
    )
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", lambda _event: None)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    return created_configs, invocations


@pytest.fixture(scope="module")
def bundled_template_compare_runs_artifacts(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Build real prior/current multi-point Summary sheets from ``config/params_template.yml``."""

    repo_root = Path(__file__).resolve().parents[1]
    config_path = repo_root / "config" / "params_template.yml"
    index_path = repo_root / "data" / "sp500tr_fred_divyield.csv"

    cfg = load_config(config_path)
    idx_series = load_index_returns(str(index_path))
    summary = consolidate_sweep_summary(SweepRunner(cfg, idx_series, seed=42).run())

    base_dir = tmp_path_factory.mktemp("bundled-template-compare")
    prior_dir = base_dir / "prior"
    current_dir = base_dir / "current"
    prior_dir.mkdir()
    current_dir.mkdir()

    prior_output = prior_dir / "prior.xlsx"
    current_output = current_dir / "current.xlsx"
    summary.to_excel(prior_output, sheet_name=SUMMARY_SHEET_NAME, index=False)
    summary.to_excel(current_output, sheet_name=SUMMARY_SHEET_NAME, index=False)

    prior_manifest_path = prior_dir / "manifest.json"
    ManifestWriter(prior_manifest_path).write(
        config_path=config_path,
        data_files=[index_path, config_path, prior_output],
        seed=42,
        cli_args={"output": str(prior_output), "config": str(config_path)},
        artifact_paths={"output": prior_output},
    )
    current_manifest_path = current_dir / "manifest.json"
    ManifestWriter(current_manifest_path).write(
        config_path=config_path,
        data_files=[index_path, config_path, current_output],
        seed=42,
        cli_args={"output": str(current_output), "config": str(config_path)},
        previous_run=prior_manifest_path,
        artifact_paths={"output": current_output},
    )

    prior_manifest = json.loads(prior_manifest_path.read_text())
    current_manifest = json.loads(current_manifest_path.read_text())
    prior_summary = pd.read_excel(prior_output, sheet_name=SUMMARY_SHEET_NAME)
    current_summary = pd.read_excel(current_output, sheet_name=SUMMARY_SHEET_NAME)
    return current_summary, current_manifest, prior_summary, prior_manifest


def test_select_compare_runs_smoke_combination_skips_ambiguous_and_rejects_unresolvable() -> None:
    """Selection helper skips non-unique Total combinations and rejects unresolvable sheets."""

    summary = pd.DataFrame(
        {
            "Agent": ["Total", "Total", "Total", "Total", "Total"],
            "Combination": ["Run0", "Run0", "Run1", "Run2", "Run3"],
            "mu_H": [0.01, 0.01, 0.02, 0.02, 0.03],
            "monthly_TE": [0.02, 0.021, 0.022, 0.023, 0.024],
            "monthly_CVaR": [-0.04, -0.041, -0.042, -0.043, -0.044],
            "monthly_BreachProb": [0.08, 0.085, 0.09, 0.095, 0.1],
        }
    )

    assert select_compare_runs_smoke_combination(summary) == "Run3"

    unresolvable = summary.iloc[:4].copy()
    with pytest.raises(ValueError, match="uniquely comparable Total combination"):
        select_compare_runs_smoke_combination(unresolvable)


def test_compare_runs_smoke_selects_unique_bundled_template_point_offline(
    monkeypatch: pytest.MonkeyPatch,
    socket_connect_guard,
    bundled_template_compare_runs_artifacts: tuple[
        pd.DataFrame, dict[str, Any], pd.DataFrame, dict[str, Any]
    ],
) -> None:
    """Offline Compare Runs smoke picks a real bundled-template point and invokes once."""

    attempts, _ = socket_connect_guard
    current_summary, current_manifest, prior_summary, prior_manifest = (
        bundled_template_compare_runs_artifacts
    )
    assert len(list_summary_combinations(current_summary)) > 1

    fake_api_key = "offline-compare-runs-secret"
    provider_config = LLMProviderConfig(
        provider_name="openai",
        credentials={"api_key": fake_api_key},
        model_name="smoke-model",
    )
    created_configs, invocations = _install_fake_compare_client(
        monkeypatch, reply="Offline fake comparison summary."
    )

    selected_combination = select_compare_runs_smoke_combination(
        current_summary, current_manifest=current_manifest
    )

    text, trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest=current_manifest,
        questions="What changed between these two runs?",
        combination=selected_combination,
        provider_config=provider_config,
    )

    _assert_compare_runs_smoke_result(
        text=text,
        trace_url=trace_url,
        payload=payload,
        expected_combination=selected_combination,
        api_key=fake_api_key,
        current_summary=current_summary,
        prior_summary=prior_summary,
        current_manifest=current_manifest,
        prior_manifest=prior_manifest,
    )
    assert text == "Offline fake comparison summary."
    assert payload.metric_catalog_a == pytest.approx(payload.metric_catalog_b)
    for axis in ("mu_H", "sigma_H", "mu_E", "sigma_E"):
        assert f'"{axis}"' in payload.prompt
    assert created_configs == [provider_config]
    assert len(invocations) == 1
    assert attempts == []


def test_compare_runs_smoke_omitted_combination_withholds_without_client_call(
    monkeypatch: pytest.MonkeyPatch,
    socket_connect_guard,
    bundled_template_compare_runs_artifacts: tuple[
        pd.DataFrame, dict[str, Any], pd.DataFrame, dict[str, Any]
    ],
) -> None:
    """Omitting ``combination`` on the bundled-template sweep withholds with zero client calls."""

    attempts, _ = socket_connect_guard
    current_summary, current_manifest, _prior_summary, _prior_manifest = (
        bundled_template_compare_runs_artifacts
    )
    assert len(list_summary_combinations(current_summary)) > 1

    provider_config = LLMProviderConfig(
        provider_name="openai",
        credentials={"api_key": "offline-compare-runs-secret"},
        model_name="smoke-model",
    )
    created_configs, invocations = _install_fake_compare_client(
        monkeypatch, reply="Should never be called."
    )

    text, trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest=current_manifest,
        questions="What changed between these two runs?",
        provider_config=provider_config,
    )

    assert text.startswith("Comparison withheld:")
    assert trace_url is None
    assert payload.status == "withheld"
    assert payload.error_category == "ambiguous_combination"
    assert payload.combination is None
    assert payload.prior_combination is None
    assert payload.metric_catalog_a == {}
    assert payload.metric_catalog_b == {}
    assert created_configs == []
    assert invocations == []
    assert attempts == []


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

    prior_manifest = json.loads(prior_manifest_path.read_text())
    current_manifest = json.loads(current_manifest_path.read_text())
    prior_summary = pd.read_excel(prior_output, sheet_name=SUMMARY_SHEET_NAME)
    current_summary = pd.read_excel(current_output, sheet_name=SUMMARY_SHEET_NAME)

    selected_combination = select_compare_runs_smoke_combination(
        current_summary, current_manifest=current_manifest
    )

    text, trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest=current_manifest,
        questions="What changed between these two runs?",
        combination=selected_combination,
        provider_config=config,
    )

    _assert_compare_runs_smoke_result(
        text=text,
        trace_url=trace_url,
        payload=payload,
        expected_combination=selected_combination,
        api_key=api_key,
        current_summary=current_summary,
        prior_summary=prior_summary,
        current_manifest=current_manifest,
        prior_manifest=prior_manifest,
    )


@pytest.mark.usefixtures("verify_default_smoke_selection", "isolate_offline_provider_settings")
@pytest.mark.parametrize(
    ("provider", "key_env", "provider_module"),
    [
        ("openai", "OPENAI_API_KEY", "langchain_openai"),
        ("azure_openai", "PA_STREAMLIT_API_KEY", "langchain_openai"),
        ("anthropic", "CLAUDE_API_STRANSKE", "langchain_anthropic"),
    ],
)
def test_weekly_review_verify_the_exact_provider_generated_config_chat_edit_in_the_opt_in_smoke(
    monkeypatch: pytest.MonkeyPatch,
    socket_connect_guard,
    provider: str,
    key_env: str,
    provider_module: str,
) -> None:
    """Exercise the opted-in smoke test through the provider SDK with offline replies."""
    pytest.importorskip(provider_module)
    import httpx
    from langsmith import tracing_context

    attempts, _ = socket_connect_guard
    monkeypatch.setattr(config_patch_chain, "_langsmith_enabled", lambda: False)
    monkeypatch.setattr(config_patch_chain, "record_fleet_event", lambda _event: None)
    monkeypatch.setenv("PA_LLM_LIVE", "1")
    monkeypatch.setenv("PA_LLM_PROVIDER", provider)
    monkeypatch.setenv("PA_LLM_MODEL", "smoke-model")
    monkeypatch.setenv("PA_LLM_BASE_URL", "https://provider.example.invalid")
    monkeypatch.setenv("PA_LLM_API_VERSION", "2024-10-21")
    monkeypatch.setenv(key_env, "offline-placeholder")

    try:
        live_config = resolve_effective_live_smoke_provider_config()
    except pytest.skip.Exception as exc:
        pytest.fail(f"Opted-in smoke config skipped unexpectedly ({exc})")
    smoke_config, _ = live_config
    expected_dashboard = resolve_llm_provider_config(provider=default_provider())
    assert smoke_config.provider_name == expected_dashboard.provider_name
    assert smoke_config.model_name == expected_dashboard.model_name
    assert smoke_config.credentials == expected_dashboard.credentials
    assert smoke_config.client_kwargs == expected_dashboard.client_kwargs
    assert smoke_config.provider_name == provider
    assert smoke_config.model_name == "smoke-model"
    if provider == "azure_openai":
        assert smoke_config.credentials.get("azure_endpoint") == "https://provider.example.invalid"
        assert smoke_config.credentials.get("api_version") == "2024-10-21"
    else:
        assert smoke_config.client_kwargs.get("base_url") == "https://provider.example.invalid"

    prompt = build_config_patch_prompt(
        current_config=CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
        instruction=CONFIG_CHAT_SMOKE_INSTRUCTION,
    )
    provider_calls = 0
    reply = ""

    def respond(request, response_type):
        nonlocal provider_calls
        assert request.method == "POST"
        assert request.url.host == "provider.example.invalid"
        if provider == "azure_openai":
            assert request.url.path == "/openai/deployments/smoke-model/chat/completions"
            assert request.url.params["api-version"] == "2024-10-21"
        elif provider == "anthropic":
            assert request.url.path == "/v1/messages"
        else:
            assert request.url.path == "/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == "smoke-model"
        user_content = [
            text
            for message in payload["messages"]
            if message["role"] == "user"
            for text in _string_values(message["content"])
        ]
        assert prompt in user_content, f"{provider} payload missing the user prompt"
        provider_calls += 1
        if provider == "anthropic":
            body = {
                "id": "msg_smoke",
                "type": "message",
                "role": "assistant",
                "model": "smoke-model",
                "content": [{"type": "text", "text": reply}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 5},
            }
        else:
            body = {
                "id": "chatcmpl_smoke",
                "object": "chat.completion",
                "created": 0,
                "model": "smoke-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": reply},
                        "finish_reason": "stop",
                    }
                ],
            }
        return response_type(200, json=body)

    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda _, req: respond(req, httpx.Response)
    )
    # Newer provider SDKs can use httpx2 in place of httpx.
    try:
        import httpx2
    except ImportError:
        pass
    else:
        monkeypatch.setattr(
            httpx2.HTTPTransport, "handle_request", lambda _, req: respond(req, httpx2.Response)
        )

    expected_patch = {"set": CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET}
    exact_reply = json.dumps({"patch": expected_patch, "summary": "Increase simulations."})
    with tracing_context(enabled=False):
        reply = exact_reply
        assert (
            run_config_chat_live_smoke(live_config).patch.set
            == CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET
        )
        reply = "```json\n" + exact_reply + "\n```"
        assert (
            run_config_chat_live_smoke(live_config).patch.set
            == CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET
        )

        reply = ""
        with pytest.raises(ValueError, match="non-empty mapping"):
            run_config_chat_live_smoke(live_config)

        for patch in (
            {},
            {"set": {"n_simulations": 2500}},
            {"set": {"n_simulations": 5000, "n_months": 24}},
        ):
            reply = json.dumps({"patch": patch})
            with pytest.raises(AssertionError, match="expected normalized patch set"):
                run_config_chat_live_smoke(live_config)

        reply = json.dumps({"patch": {**expected_patch, "remove": ["sleeve_max_te"]}})
        with pytest.raises(AssertionError, match="expected only patch.set"):
            run_config_chat_live_smoke(live_config)

        reply = json.dumps({"patch": expected_patch, "risk_flags": ["llm_fallback_heuristic"]})
        with pytest.raises(AssertionError, match="heuristic"):
            run_config_chat_live_smoke(live_config)

        reply = json.dumps(
            {"patch": expected_patch, "summary": "Applied heuristic instruction parsing."}
        )
        with pytest.raises(AssertionError, match="heuristic summary"):
            run_config_chat_live_smoke(live_config)

    assert provider_calls == 9
    assert attempts == []


def run_config_chat_live_smoke(
    live_llm_config: tuple[LLMProviderConfig, str],
) -> ConfigPatchChainResult:
    """Run the opted-in Config Chat smoke through the production provider chain.

    Succeeds only when the hosted provider returns the exact normalized smoke patch.
    """

    config, api_key = live_llm_config
    # A live smoke run needs a fresh provider response even if LangChain has a global cache.
    config = replace(config, client_kwargs={**config.client_kwargs, "cache": False})

    result = run_config_patch_provider_chain(
        current_config=CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
        instruction=CONFIG_CHAT_SMOKE_INSTRUCTION,
        provider_config=config,
    )

    assert_exact_provider_config_chat_patch(
        result, expected_patch_set=CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET
    )
    assert result.patch.set == CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET
    _assert_secret_absent(api_key, result.summary, result.trace_url, result.patch.set)
    return result


@pytest.mark.slow
@pytest.mark.live_llm
def test_config_chat_live(live_llm_config: tuple[LLMProviderConfig, str]) -> None:
    run_config_chat_live_smoke(live_llm_config)
