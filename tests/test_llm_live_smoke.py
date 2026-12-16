"""Opt-in live LLM smoke tests for dashboard LLM boundaries."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import pytest

from dashboard.components.llm_settings import default_provider, resolve_llm_provider_config
from pa_core.llm import config_patch_chain
from pa_core.llm.compare_runs import compare_runs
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
    assert any(
        name.startswith(_OFFLINE_CONFIG_CHAT_REGRESSION) for name in collected_names
    ), collected.stdout
    live_tests = {"test_explain_results_live", "test_compare_runs_live", "test_config_chat_live"}
    assert collected_names.isdisjoint(live_tests), collected.stdout
    assert len(collected_lines) == 6, (
        "default smoke selection should collect only the opt-in guard, effective provider "
        "config regression, issue acceptance argv regression, and offline Config Chat "
        f"regressions, got {collected_lines!r}"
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
