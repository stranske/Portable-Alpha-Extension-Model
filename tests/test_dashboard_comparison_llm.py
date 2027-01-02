from __future__ import annotations

import json
import os
import runpy
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest

import dashboard.components.comparison_llm as comparison_module
from dashboard import app


class _FakeContext:
    def __enter__(self) -> "_FakeContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


@dataclass
class _DownloadCall:
    label: str
    data: str
    file_name: str
    mime: str


class FakeStreamlit:
    def __init__(self, *, button_value: bool) -> None:
        self.session_state: dict[str, Any] = {}
        self.button_value = button_value
        self.downloads: list[_DownloadCall] = []
        self.messages: list[tuple[str, str]] = []

    def subheader(self, message: str) -> None:
        self.messages.append(("subheader", message))

    def caption(self, message: str) -> None:
        self.messages.append(("caption", message))

    def text(self, message: str) -> None:
        self.messages.append(("text", message))

    def warning(self, message: str) -> None:
        self.messages.append(("warning", message))

    def info(self, message: str) -> None:
        self.messages.append(("info", message))

    def markdown(self, message: str) -> None:
        self.messages.append(("markdown", message))

    def text_area(self, label: str, value: str, key: str, help: str) -> str:
        self.session_state.setdefault(key, value)
        return str(self.session_state[key])

    def expander(self, label: str, expanded: bool = False) -> _FakeContext:
        self.messages.append(("expander", label))
        return _FakeContext()

    def selectbox(self, label: str, options: list[str], index: int, key: str) -> str:
        self.session_state.setdefault(key, options[index])
        return str(self.session_state[key])

    def text_input(
        self, label: str, value: str, key: str, type: str | None = None, help: str | None = None
    ) -> str:
        self.session_state.setdefault(key, value)
        return str(self.session_state[key])

    def button(self, label: str, key: str | None = None) -> bool:
        self.messages.append(("button", label))
        return self.button_value

    def spinner(self, text: str) -> _FakeContext:
        self.messages.append(("spinner", text))
        return _FakeContext()

    def error(self, message: str) -> None:
        self.messages.append(("error", message))

    def columns(self, n: int) -> list[_FakeContext]:
        return [_FakeContext() for _ in range(n)]

    def download_button(self, label: str, data: str, file_name: str, mime: str) -> None:
        self.downloads.append(_DownloadCall(label=label, data=data, file_name=file_name, mime=mime))


def test_prior_load_failure_shows_sanitized_error_and_recovers(monkeypatch) -> None:
    run_key = "prior-load-failure"
    marker = "synthetic-prior-load-secret"
    prior_manifest = {"seed": 1, "cli_args": {"output": "prior.xlsx"}}
    prior_summary = pd.DataFrame({"monthly_TE": [0.01]})
    toggle = {"fail": True}

    def resolve_prior(*args, **kwargs):
        if toggle["fail"]:
            raise RuntimeError(f"prior read failed for {marker}")
        return prior_manifest, prior_summary, None

    fake_st = FakeStreamlit(button_value=False)
    fake_st.session_state["comparison_llm_cache"] = {
        "stale-comparison-id": comparison_module.ComparisonLLMResult(
            text="stale narrative",
            trace_url=None,
            created_at="2020-01-01T00:00:00+00:00",
            comparison_id="stale-comparison-id",
        )
    }
    fake_st.session_state["comparison_payload::stale-comparison-id"] = (
        comparison_module.CompareRunsPayload(
            config_diff="stale",
            metric_catalog_a={},
            metric_catalog_b={},
            prompt="stale",
            questions="stale",
            prior_manifest_path=None,
            prior_summary_path=None,
            status="success",
        )
    )
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "_resolve_prior_inputs", resolve_prior)

    summary_df = pd.DataFrame({"monthly_TE": [0.02]})
    manifest_data = {"seed": 1, "previous_run": "prior.json"}
    comparison_module.render_comparison_llm_panel(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key=run_key,
    )

    prior_error_key = f"{comparison_module._PRIOR_LOAD_ERROR_KEY}::{run_key}"
    assert fake_st.session_state[prior_error_key].startswith("Prior run inputs unavailable")
    assert marker not in fake_st.session_state[prior_error_key]
    assert any(
        kind == "error" and marker not in text and text.startswith("Prior run inputs unavailable")
        for kind, text in fake_st.messages
    )
    assert fake_st.downloads == []
    assert not any(
        kind == "markdown" and "stale narrative" in text for kind, text in fake_st.messages
    )

    toggle["fail"] = False
    fake_st.messages.clear()
    comparison_module.render_comparison_llm_panel(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key=run_key,
    )

    assert prior_error_key not in fake_st.session_state
    assert not any(kind == "error" for kind, _ in fake_st.messages)
    assert any(kind == "info" and "Click Compare Runs" in text for kind, text in fake_st.messages)


def test_comparison_panel_resolves_prior_inputs_once_per_render(monkeypatch, tmp_path) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as backend

    prior_output = tmp_path / "prior.xlsx"
    prior_manifest_path = tmp_path / "prior.json"
    pd.DataFrame({"monthly_TE": [0.01]}).to_excel(prior_output, sheet_name="Summary", index=False)
    prior_manifest_path.write_text(
        json.dumps(
            {
                "seed": 7,
                "config": {"theta_extpa": 0.2},
                "cli_args": {"output": str(prior_output)},
            }
        )
    )

    load_calls: list[int] = []

    def flaky_prior_summary(*_args, **_kwargs):
        load_calls.append(1)
        te = 0.01 if len(load_calls) == 1 else 0.99
        return pd.DataFrame({"monthly_TE": [te]}), prior_output

    fake_st = FakeStreamlit(button_value=True)
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "load_prior_summary", flaky_prior_summary)
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(backend, "record_fleet_event", lambda *args, **kwargs: None)
    captured: dict[str, Any] = {}

    def fake_compare_runs(**kwargs):
        captured.update(kwargs)
        return (
            "Generated comparison",
            None,
            comparison_module.CompareRunsPayload(
                config_diff="- seed: 1 -> 2",
                metric_catalog_a={"monthly_TE": 0.02},
                metric_catalog_b={
                    "monthly_TE": float(kwargs["prior_summary"]["monthly_TE"].iloc[0])
                },
                prompt="prompt",
                questions="questions",
                prior_manifest_path=str(prior_manifest_path),
                prior_summary_path=str(prior_output),
            ),
        )

    monkeypatch.setattr(comparison_module, "compare_runs", fake_compare_runs)
    monkeypatch.setattr(comparison_module, "default_api_key", lambda provider: "test-key")
    monkeypatch.setattr(comparison_module, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(
        comparison_module,
        "resolve_llm_provider_config",
        lambda **kwargs: type(
            "Cfg",
            (),
            {"provider_name": "openai", "model_name": "gpt-4o-mini"},
        )(),
    )
    monkeypatch.setattr(backend, "_invoke_comparison_llm", lambda prompt, **kwargs: "ok")

    summary_df = pd.DataFrame({"monthly_TE": [0.02]})
    manifest_data = {"seed": 9, "previous_run": str(prior_manifest_path)}
    comparison_module.render_comparison_llm_panel(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key="prior-snapshot-once",
    )

    assert len(load_calls) == 1
    assert float(captured["prior_summary"]["monthly_TE"].iloc[0]) == pytest.approx(0.01)
    identity = comparison_module._comparison_identity(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key="prior-snapshot-once",
        prior_summary_df=captured["prior_summary"],
        prior_manifest_data=captured["prior_manifest"],
    )
    assert identity is not None
    cached = fake_st.session_state["comparison_llm_cache"][identity]
    assert cached.comparison_id == identity


def test_prior_load_failure_on_compare_button_shows_sanitized_error(monkeypatch) -> None:
    run_key = "prior-load-failure-button"
    marker = "synthetic-prior-load-secret-on-compare"

    def resolve_prior(*args, **kwargs):
        raise RuntimeError(f"prior read failed for {marker}")

    fake_st = FakeStreamlit(button_value=True)
    compare_calls = {"n": 0}

    def compare_runs(**kwargs):
        compare_calls["n"] += 1
        raise AssertionError("compare_runs should not run when prior load fails")

    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "_resolve_prior_inputs", resolve_prior)
    monkeypatch.setattr(comparison_module, "compare_runs", compare_runs)

    summary_df = pd.DataFrame({"monthly_TE": [0.02]})
    manifest_data = {"seed": 1, "previous_run": "prior.json"}
    comparison_module.render_comparison_llm_panel(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key=run_key,
    )

    prior_error_key = f"{comparison_module._PRIOR_LOAD_ERROR_KEY}::{run_key}"
    assert compare_calls["n"] == 0
    assert fake_st.session_state[prior_error_key].startswith("Prior run inputs unavailable")
    assert marker not in fake_st.session_state[prior_error_key]
    error_messages = [text for kind, text in fake_st.messages if kind == "error"]
    assert error_messages
    assert all(marker not in text for text in error_messages)
    assert any(text.startswith("Prior run inputs unavailable") for text in error_messages)
    assert fake_st.downloads == []


@pytest.mark.parametrize("button_value", [False, True])
def test_prior_load_fail_once_preserves_error_until_next_render(monkeypatch, button_value) -> None:
    marker = "synthetic-prior-load-secret"
    summary = pd.DataFrame({"monthly_TE": [0.02]})
    prior_summary = pd.DataFrame({"monthly_TE": [0.01]})
    fake_st = FakeStreamlit(button_value=button_value)
    load_calls = 0
    generated = []

    def load_prior_summary(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        if load_calls == 1:
            raise RuntimeError(marker)
        return prior_summary, None

    def compare_runs(**kwargs):
        generated.append(kwargs["prior_summary"])
        return (
            "Recovered comparison",
            None,
            comparison_module.CompareRunsPayload(
                config_diff="",
                metric_catalog_a={},
                metric_catalog_b={},
                prompt="prompt",
                questions="questions",
                prior_manifest_path=None,
                prior_summary_path=None,
            ),
        )

    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "load_prior_summary", load_prior_summary)
    monkeypatch.setattr(comparison_module, "compare_runs", compare_runs)
    monkeypatch.setattr(comparison_module, "resolve_llm_provider_config", lambda **kwargs: None)

    def render():
        comparison_module.render_comparison_llm_panel(
            summary_df=summary,
            manifest_data={"seed": 2},
            run_key="fail-once",
            prior_manifest_data={"seed": 1},
        )

    render()

    errors = [message for kind, message in fake_st.messages if kind == "error"]
    assert len(errors) == 1
    assert errors[0].startswith("Prior run inputs unavailable")
    assert marker not in errors[0]
    assert ("info", comparison_module._MISSING_MESSAGE) not in fake_st.messages
    assert not generated
    assert load_calls == 1

    fake_st.messages.clear()
    fake_st.button_value = True
    render()

    assert ("markdown", "Recovered comparison") in fake_st.messages
    assert not any(kind == "error" for kind, _ in fake_st.messages)
    assert len(generated) == 1 and generated[0] is prior_summary
    assert load_calls == 2


def test_render_comparison_llm_panel_shows_default_message(monkeypatch) -> None:
    fake_st = FakeStreamlit(button_value=False)
    monkeypatch.setattr(comparison_module, "st", fake_st)

    comparison_module.render_comparison_llm_panel(
        summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
        manifest_data={"previous_run": "prior_manifest.json"},
        run_key="run-a-vs-run-b",
    )

    assert "comparison_llm_cache" in fake_st.session_state
    assert any(kind == "subheader" and "LLM Comparison" in text for kind, text in fake_st.messages)
    assert any(kind == "info" and "Click Compare Runs" in text for kind, text in fake_st.messages)


def test_render_comparison_llm_panel_generates_output_and_downloads(monkeypatch) -> None:
    fake_st = FakeStreamlit(button_value=True)
    question = "Explain the rise in tracking error"
    fake_st.session_state[f"{comparison_module._QUESTIONS_KEY}::run-a-vs-run-b"] = question
    captured: dict[str, Any] = {}
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "default_api_key", lambda provider: "test-key")
    monkeypatch.setattr(comparison_module, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(comparison_module, "resolve_llm_provider_config", lambda **kwargs: object())
    monkeypatch.setattr(
        comparison_module,
        "compare_runs",
        lambda **kwargs: captured.update(kwargs)
        or (
            "Generated comparison",
            "https://smith.langchain.com/r/trace-id",
            comparison_module.CompareRunsPayload(
                config_diff="- seed: 1 -> 2",
                metric_catalog_a={"monthly_TE": 0.02},
                metric_catalog_b={"monthly_TE": 0.01},
                prompt="prompt",
                questions="questions",
                prior_manifest_path="prior_manifest.json",
                prior_summary_path="prior.xlsx",
            ),
        ),
    )
    monkeypatch.setattr(comparison_module, "load_prior_manifest", lambda manifest_data: ({}, None))
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )

    comparison_module.render_comparison_llm_panel(
        summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
        manifest_data={"previous_run": "prior_manifest.json"},
        run_key="run-a-vs-run-b",
    )

    assert any(
        kind == "markdown" and "Generated comparison" in text for kind, text in fake_st.messages
    )
    assert any(kind == "caption" and "Trace URL" in text for kind, text in fake_st.messages)
    assert any(item.label == "Download TXT" for item in fake_st.downloads)
    assert any(item.label == "Download JSON" for item in fake_st.downloads)

    txt_export = next(item for item in fake_st.downloads if item.label == "Download TXT")
    assert "Config Diff" in txt_export.data
    assert "- seed: 1 -> 2" in txt_export.data
    assert "Trace URL: https://smith.langchain.com/r/trace-id" in txt_export.data

    json_export = next(item for item in fake_st.downloads if item.label == "Download JSON")
    assert '"config_diff": "- seed: 1 -> 2"' in json_export.data
    assert '"trace_url": "https://smith.langchain.com/r/trace-id"' in json_export.data

    assert captured["questions"] == question


def _two_combination_dashboard_summary(*, reverse: bool = False) -> pd.DataFrame:
    run0 = [
        {
            "Agent": "Base",
            "Combination": "Run0",
            "monthly_TE": 0.0,
            "monthly_CVaR": -0.025,
            "monthly_BreachProb": 0.0,
        },
        {
            "Agent": "Total",
            "Combination": "Run0",
            "monthly_TE": 0.005798,
            "monthly_CVaR": -0.031,
            "monthly_BreachProb": 0.0125,
        },
    ]
    run1 = [
        {
            "Agent": "Base",
            "Combination": "Run1",
            "monthly_TE": 0.0,
            "monthly_CVaR": -0.025,
            "monthly_BreachProb": 0.0,
        },
        {
            "Agent": "Total",
            "Combination": "Run1",
            "monthly_TE": 0.006346,
            "monthly_CVaR": -0.044,
            "monthly_BreachProb": 0.017917,
        },
    ]
    return pd.DataFrame(run1 + run0 if reverse else run0 + run1)


def test_comparison_panel_reordered_two_combination_summaries_zero_delta_and_selection_switch(
    monkeypatch, tmp_path
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as backend
    from dashboard.components import llm_settings

    results_module = runpy.run_path(str(Path("dashboard/pages/4_Results.py")))
    render_comparison_panel = results_module["_render_comparison_panel"]

    fake_st = FakeStreamlit(button_value=True)
    render_comparison_panel.__globals__["st"] = fake_st
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "compare_runs", backend.compare_runs)
    monkeypatch.setattr(
        llm_settings,
        "read_secret",
        {"PA_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "synthetic-key"}.get,
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))

    prompts: list[str] = []
    monkeypatch.setattr(
        backend,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: prompts.append(prompt) or f"Narrative #{len(prompts)}",
    )

    current_output = tmp_path / "SweepOutputs.xlsx"
    prior_output = tmp_path / "PriorSweepOutputs.xlsx"
    prior_manifest_path = tmp_path / "prior_manifest.json"

    _two_combination_dashboard_summary(reverse=False).to_excel(
        current_output, sheet_name="Summary", index=False
    )
    _two_combination_dashboard_summary(reverse=True).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path.write_text(
        json.dumps(
            {
                "git_commit": "test",
                "timestamp": "2026-01-01T00:00:00+00:00",
                "seed": 42,
                "config": {},
                "data_files": {"data/index.csv": "hash"},
                "cli_args": {"output": str(prior_output), "index": "data/index.csv"},
            }
        )
    )
    current_manifest = {"seed": 42, "previous_run": str(prior_manifest_path)}

    def _render(combination: str, *, button: bool) -> None:
        fake_st.button_value = button
        fake_st.messages.clear()
        fake_st.downloads.clear()
        loaded_summary, _ = app.load_results_workbook(str(current_output))
        chosen_prior = results_module["_resolve_chosen_prior_run"](prior_manifest_path)
        render_comparison_panel(
            summary=loaded_summary,
            manifest_data=current_manifest,
            xlsx=str(current_output),
            combination=combination,
            chosen_prior=chosen_prior,
            render_panel=comparison_module.render_comparison_llm_panel,
        )

    _render("Run1", button=True)

    assert len(prompts) == 1
    assert '"combination": "Run1"' in prompts[0]
    assert "0.006346" in prompts[0]
    assert "0.005798" not in prompts[0]
    assert [item.file_name for item in fake_st.downloads] == [
        "comparison_llm_SweepOutputs_Run1.txt",
        "comparison_llm_SweepOutputs_Run1.json",
    ]
    run1_txt = fake_st.downloads[0].data
    run1_json = json.loads(fake_st.downloads[1].data)
    assert "Combination: Run1" in run1_txt
    assert run1_json["combination"] == "Run1"
    assert run1_json["prior_combination"] == "Run1"
    assert run1_json["metric_catalog_a"] == run1_json["metric_catalog_b"]
    assert run1_json["metric_catalog_a"]["monthly_TE"] == pytest.approx(0.006346)
    (run1_line,) = fleet_path.read_text(encoding="utf-8").splitlines()
    run1_domain = json.loads(run1_line)["domain"]
    assert run1_domain["metric_delta"] == 0.0
    assert isinstance(run1_domain["metric_delta"], float)
    assert run1_domain["combination"] == "Run1"

    # Switching selection invalidates cache and regenerates exports for Run0 with zero delta.
    _render("Run0", button=False)
    assert fake_st.downloads == []
    assert len(prompts) == 1

    _render("Run0", button=True)
    assert len(prompts) == 2
    assert '"combination": "Run0"' in prompts[1]
    assert "0.005798" in prompts[1]
    assert "0.006346" not in prompts[1]
    assert [item.file_name for item in fake_st.downloads] == [
        "comparison_llm_SweepOutputs_Run0.txt",
        "comparison_llm_SweepOutputs_Run0.json",
    ]
    run0_json = json.loads(fake_st.downloads[1].data)
    assert run0_json["comparison_id"] != run1_json["comparison_id"]
    assert run0_json["combination"] == "Run0"
    assert run0_json["metric_catalog_a"] == run0_json["metric_catalog_b"]
    assert run0_json["metric_catalog_a"]["monthly_TE"] == pytest.approx(0.005798)
    _, run0_line = fleet_path.read_text(encoding="utf-8").splitlines()
    run0_domain = json.loads(run0_line)["domain"]
    assert run0_domain["metric_delta"] == 0.0
    assert isinstance(run0_domain["metric_delta"], float)
    assert run0_domain["combination"] == "Run0"


@pytest.mark.parametrize("mode", ["missing_prior", "ambiguous"])
@pytest.mark.parametrize("fleet_status", ["withheld", "no_secret"])
def test_comparison_panel_withheld_downloads_and_fleet_carry_no_fabricated_delta(
    monkeypatch, tmp_path, mode, fleet_status
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as backend
    from dashboard.components import llm_settings

    fake_st = FakeStreamlit(button_value=True)
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "compare_runs", backend.compare_runs)
    monkeypatch.setattr(
        llm_settings,
        "read_secret",
        {"PA_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "synthetic-key"}.get,
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    if fleet_status == "withheld":
        monkeypatch.setenv("LANGSMITH_API_KEY", "synthetic-tracing")
    else:
        monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    fleet_path = tmp_path / "fleet.ndjson"
    fleet_events: list[backend.FleetContext] = []
    record_fleet_event = backend.record_fleet_event

    def capture_fleet_event(context: backend.FleetContext) -> None:
        fleet_events.append(context)
        record_fleet_event(context, path=fleet_path)

    monkeypatch.setattr(backend, "record_fleet_event", capture_fleet_event)

    prompts: list[str] = []
    monkeypatch.setattr(
        backend,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: prompts.append(prompt) or "SHOULD NOT RUN",
    )

    current_summary = _two_combination_dashboard_summary(reverse=False)
    if mode == "missing_prior":
        prior_summary = _two_combination_dashboard_summary(reverse=False).assign(
            Combination=lambda df: df["Combination"].replace({"Run0": "Run2", "Run1": "Run3"})
        )
        selected_combo = "Run1"
    else:
        prior_summary = _two_combination_dashboard_summary(reverse=True)
        selected_combo = None

    comparison_module.render_comparison_llm_panel(
        summary_df=current_summary,
        manifest_data={"seed": 42},
        run_key=f"withheld-{mode}",
        prior_summary_df=prior_summary,
        prior_manifest_data={"seed": 42},
        combination=selected_combo,
    )

    assert prompts == []
    assert len(fleet_events) == 1
    assert fleet_events[0].metric_delta is None
    assert fleet_events[0].validation_status == "withheld"
    assert len(fake_st.downloads) == 2
    txt_export = next(item.data for item in fake_st.downloads if item.mime == "text/plain")
    json_export = json.loads(
        next(item.data for item in fake_st.downloads if item.mime == "application/json")
    )
    assert "Comparison withheld:" in txt_export
    assert "delta=" not in txt_export
    assert json_export["status"] == "withheld"
    assert json_export["metric_catalog_a"] == {}
    assert json_export["metric_catalog_b"] == {}
    assert json_export["withheld_reason"]
    record = json.loads(fleet_path.read_text(encoding="utf-8").splitlines()[-1])
    assert record["status"] == fleet_status
    assert record["domain"]["validation_status"] == "withheld"
    assert record["domain"]["metric_delta"] is None


def test_comparison_identity_treats_blank_prior_combination_like_omitted(
    monkeypatch,
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as backend

    fake_st = FakeStreamlit(button_value=True)
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "compare_runs", backend.compare_runs)
    monkeypatch.setattr(comparison_module, "default_api_key", lambda provider: "test-key")
    monkeypatch.setattr(comparison_module, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(
        comparison_module,
        "resolve_llm_provider_config",
        lambda **kwargs: type(
            "Cfg",
            (),
            {"provider_name": "openai", "model_name": "gpt-4o-mini"},
        )(),
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(backend, "record_fleet_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        backend,
        "_invoke_comparison_llm",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    current_summary = _two_combination_dashboard_summary(reverse=False)
    prior_summary = pd.DataFrame(
        {
            "Agent": ["Total"],
            "Combination": ["Run2"],
            "monthly_TE": [0.01],
            "monthly_CVaR": [-0.02],
        }
    )
    common = {
        "summary_df": current_summary,
        "manifest_data": {"seed": 42},
        "run_key": "blank-prior-identity",
        "prior_summary_df": prior_summary,
        "prior_manifest_data": {"seed": 42},
        "combination": "Run1",
    }
    omitted_id = comparison_module._comparison_identity(
        **common,
        prior_combination=None,
    )
    blank_id = comparison_module._comparison_identity(
        **common,
        prior_combination=" ",
    )
    assert omitted_id is not None
    assert blank_id == omitted_id

    comparison_module.render_comparison_llm_panel(
        **common,
        prior_combination=" ",
    )
    payload = fake_st.session_state[f"comparison_payload::{blank_id}"]
    assert payload.status == "withheld"
    assert payload.metric_catalog_a == {}
    assert payload.metric_catalog_b == {}
    txt_export = next(item.data for item in fake_st.downloads if item.mime == "text/plain")
    assert "Comparison withheld:" in txt_export
    assert "delta=" not in txt_export


def test_same_path_rerun_invalidates_comparison(monkeypatch, tmp_path) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as backend
    from dashboard.components import llm_settings

    results_module = runpy.run_path(str(Path("dashboard/pages/4_Results.py")))
    render_comparison_panel = results_module["_render_comparison_panel"]

    fake_st = FakeStreamlit(button_value=True)
    render_comparison_panel.__globals__["st"] = fake_st
    monkeypatch.setattr(comparison_module, "st", fake_st)

    env = {
        "PA_LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": "synthetic-openai-secret",
        "AZURE_OPENAI_API_KEY": "synthetic-azure-secret",
        "PA_LLM_BASE_URL": "https://initial.openai.azure.com",
        "PA_LLM_API_VERSION": "2025-01-01",
    }
    monkeypatch.setattr(llm_settings, "read_secret", env.get)
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(backend, "record_fleet_event", lambda *args, **kwargs: None)

    calls: list[dict[str, Any]] = []

    def fake_invoke(prompt: str, **kwargs: Any) -> str:
        provider_config = kwargs.get("provider_config")
        calls.append(
            {
                "prompt": prompt,
                "provider": getattr(provider_config, "provider_name", kwargs.get("provider_name")),
                "model": getattr(provider_config, "model_name", kwargs.get("model_name")),
            }
        )
        return f"Narrative #{len(calls)}"

    monkeypatch.setattr(backend, "_invoke_comparison_llm", fake_invoke)

    current_output = tmp_path / "Outputs.xlsx"
    prior_output = tmp_path / "PriorOutputs.xlsx"
    prior_manifest_path = tmp_path / "prior_manifest.json"

    current_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.02], "monthly_CVaR": [-0.03]}
    )
    prior_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.02]}
    )
    current_summary.to_excel(current_output, sheet_name="Summary", index=False)
    prior_summary.to_excel(prior_output, sheet_name="Summary", index=False)

    prior_manifest: dict[str, Any] = {
        "git_commit": "test",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "seed": 11,
        "run_name": "prior-run-1",
        "config_hash": "prior-cfg-1",
        "config": {"theta_extpa": 0.2},
        "data_files": {"data/index.csv": "hash"},
        "cli_args": {"output": str(prior_output), "n_sims": 100, "index": "data/index.csv"},
    }
    prior_manifest_path.write_text(json.dumps(prior_manifest))

    current_manifest: dict[str, Any] = {
        "seed": 22,
        "run_name": "current-run-1",
        "config_hash": "current-cfg-1",
        "config": {"theta_extpa": 0.5},
        "cli_args": {"output": str(current_output), "n_sims": 100},
        "previous_run": str(prior_manifest_path),
    }
    run_key = f"{current_output.resolve()}::{prior_manifest_path.resolve()}"

    def render(*, button: bool) -> None:
        fake_st.button_value = button
        fake_st.messages.clear()
        fake_st.downloads.clear()
        loaded_summary, _ = app.load_results_workbook(str(current_output))
        chosen_prior = results_module["_resolve_chosen_prior_run"](prior_manifest_path)
        render_comparison_panel(
            summary=loaded_summary,
            manifest_data=current_manifest,
            xlsx=str(current_output),
            chosen_prior=chosen_prior,
            render_panel=comparison_module.render_comparison_llm_panel,
        )

    def assert_stale_hidden(expected_calls: int) -> None:
        assert len(calls) == expected_calls
        assert not any(kind == "markdown" for kind, _ in fake_st.messages)
        assert any(
            kind == "info" and comparison_module._DEFAULT_TEXT in text
            for kind, text in fake_st.messages
        )
        assert fake_st.downloads == []

    def assert_active_output(expected_calls: int) -> tuple[str, dict[str, Any]]:
        assert len(calls) == expected_calls
        expected_narrative = f"Narrative #{expected_calls}"
        assert any(
            kind == "markdown" and expected_narrative in text for kind, text in fake_st.messages
        )
        assert len(fake_st.downloads) == 2
        txt_data = next(item.data for item in fake_st.downloads if item.mime == "text/plain")
        json_data = json.loads(
            next(item.data for item in fake_st.downloads if item.mime == "application/json")
        )
        assert expected_narrative in txt_data
        assert json_data["text"] == expected_narrative
        assert json_data["comparison_id"]
        assert json_data["comparison_id"] in txt_data
        assert all("synthetic-" not in item.data for item in fake_st.downloads)
        return txt_data, json_data

    # 1. Initial generation at the two paths.
    render(button=True)
    _, first_json = assert_active_output(1)

    # 2. Second render: same-path current summary replacement must hide old narrative/downloads.
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.04], "monthly_CVaR": [-0.05]}).to_excel(
        current_output, sheet_name="Summary", index=False
    )
    render(button=False)
    assert_stale_hidden(1)

    render(button=True)
    _, second_json = assert_active_output(2)
    assert second_json["comparison_id"] != first_json["comparison_id"]
    assert second_json["metric_catalog_a"]["monthly_TE"] == pytest.approx(0.04)

    # Unchanged-input reuse (both passive and active renders).
    render(button=False)
    _, reused_passive_json = assert_active_output(2)
    assert reused_passive_json["comparison_id"] == second_json["comparison_id"]

    render(button=True)
    _, reused_active_json = assert_active_output(2)
    assert reused_active_json["comparison_id"] == second_json["comparison_id"]

    # 3. Same-path prior summary replacement invalidates stale narrative and downloads.
    prior_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.015], "monthly_CVaR": [-0.025]}
    )
    prior_summary.to_excel(prior_output, sheet_name="Summary", index=False)
    render(button=False)
    assert_stale_hidden(2)

    render(button=True)
    _, third_json = assert_active_output(3)
    assert third_json["comparison_id"] != second_json["comparison_id"]
    assert third_json["metric_catalog_b"]["monthly_TE"] == pytest.approx(0.015)

    # 4. Same-path current manifest change invalidates stale narrative and downloads.
    current_manifest = {
        **current_manifest,
        "seed": 33,
        "config": {"theta_extpa": 0.75},
    }
    render(button=False)
    assert_stale_hidden(3)

    render(button=True)
    txt_after_curr_manifest, fourth_json = assert_active_output(4)
    assert fourth_json["comparison_id"] != third_json["comparison_id"]
    assert "config.theta_extpa: 0.2 -> 0.75" in fourth_json["config_diff"]
    assert "config.theta_extpa: 0.2 -> 0.75" in txt_after_curr_manifest

    # 5. Same-path prior manifest replacement invalidates stale narrative and downloads.
    prior_manifest = {
        **prior_manifest,
        "seed": 19,
        "config": {"theta_extpa": 0.35},
    }
    prior_manifest_path.write_text(json.dumps(prior_manifest))
    render(button=False)
    assert_stale_hidden(4)

    render(button=True)
    txt_after_prior_manifest, fifth_json = assert_active_output(5)
    assert fifth_json["comparison_id"] != fourth_json["comparison_id"]
    assert "config.theta_extpa: 0.35 -> 0.75" in fifth_json["config_diff"]
    assert "config.theta_extpa: 0.35 -> 0.75" in txt_after_prior_manifest

    # 6. Credential changes alone do NOT invalidate cached output or leak into identity/exports.
    fake_st.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::openai"] = (
        "synthetic-rotated-openai-key"
    )
    render(button=False)
    _, rotated_key_json = assert_active_output(5)
    assert rotated_key_json["comparison_id"] == fifth_json["comparison_id"]
    assert "synthetic-rotated-openai-key" not in rotated_key_json["comparison_id"]

    # 7. Request-setting changes: questions, effective model, provider, endpoint, API version.
    fake_st.session_state[f"{comparison_module._QUESTIONS_KEY}::{run_key}"] = (
        "Focus on CVaR movement after parameter change."
    )
    render(button=False)
    assert_stale_hidden(5)
    render(button=True)
    _, sixth_json = assert_active_output(6)
    assert sixth_json["questions"] == "Focus on CVaR movement after parameter change."

    fake_st.session_state[f"{comparison_module._MODEL_KEY}::{run_key}"] = "gpt-4.1-mini"
    render(button=False)
    assert_stale_hidden(6)
    render(button=True)
    assert_active_output(7)

    fake_st.session_state[f"{comparison_module._PROVIDER_KEY}::{run_key}"] = "azure_openai"
    fake_st.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::azure_openai"] = (
        "synthetic-azure-secret"
    )
    render(button=False)
    assert_stale_hidden(7)
    render(button=True)
    assert_active_output(8)

    fake_st.session_state[f"{comparison_module._BASE_URL_KEY}::{run_key}"] = (
        "https://updated.openai.azure.com"
    )
    render(button=False)
    assert_stale_hidden(8)
    render(button=True)
    assert_active_output(9)

    fake_st.session_state[f"{comparison_module._API_VERSION_KEY}::{run_key}"] = "2025-04-01-preview"
    render(button=False)
    assert_stale_hidden(9)
    render(button=True)
    assert_active_output(10)

    # 8. Fallback payloads allow explicit retry on Compare Runs (e.g. after fixing API key)
    #    without changing comparison identity, while successful results reuse cache.
    fake_st.session_state[f"{comparison_module._QUESTIONS_KEY}::{run_key}"] = (
        "Retry after transient provider failure."
    )
    should_fail = True

    def flaky_invoke(prompt: str, **kwargs: Any) -> str:
        provider_config = kwargs.get("provider_config")
        calls.append(
            {
                "prompt": prompt,
                "provider": getattr(provider_config, "provider_name", kwargs.get("provider_name")),
                "model": getattr(provider_config, "model_name", kwargs.get("model_name")),
            }
        )
        if should_fail:
            raise RuntimeError("transient provider error")
        return f"Narrative #{len(calls)}"

    monkeypatch.setattr(backend, "_invoke_comparison_llm", flaky_invoke)
    render(button=True)
    assert len(calls) == 11
    fallback_json = json.loads(
        next(item.data for item in fake_st.downloads if item.mime == "application/json")
    )
    assert fallback_json["status"] == "fallback"

    # Passive render keeps fallback output visible.
    render(button=False)
    assert len(calls) == 11
    assert len(fake_st.downloads) == 2

    # Fixing credentials and clicking Compare Runs retries at the same comparison_id.
    should_fail = False
    fake_st.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::azure_openai"] = (
        "synthetic-recovered-azure-secret"
    )
    render(button=True)
    _, recovered_json = assert_active_output(12)
    assert recovered_json["status"] == "success"
    assert recovered_json["comparison_id"] == fallback_json["comparison_id"]


def test_comparison_panel_passes_config_snapshot_diff_to_provider_and_exports(
    monkeypatch, tmp_path
):
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as backend
    from pa_core.llm.provider import LLMProviderConfig

    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"monthly_TE": [0.01]}).to_excel(prior_output, sheet_name="Summary", index=False)
    prior_manifest_path = tmp_path / "prior.json"
    prior_manifest_path.write_text(
        json.dumps(
            {
                "seed": 17,
                "config": {"theta_extpa": 0.2},
                "cli_args": {"output": str(prior_output)},
            }
        )
    )
    fake_st = FakeStreamlit(button_value=True)
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "default_api_key", lambda provider: "test-key")
    monkeypatch.setattr(comparison_module, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(
        comparison_module,
        "resolve_llm_provider_config",
        lambda **kwargs: LLMProviderConfig(
            provider_name="openai", credentials={"api_key": "test-key"}
        ),
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(backend, "record_fleet_event", lambda *args, **kwargs: None)
    captured_prompts: list[str] = []
    monkeypatch.setattr(
        backend,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: captured_prompts.append(prompt) or "Provider comparison",
    )

    summary_df = pd.DataFrame({"monthly_TE": [0.02]})
    manifest_data = {
        "seed": 17,
        "config": {"theta_extpa": 0.8},
        "previous_run": str(prior_manifest_path),
    }
    comparison_module.render_comparison_llm_panel(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key="config-snapshot",
    )

    identity = comparison_module._comparison_identity(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key="config-snapshot",
    )
    payload = fake_st.session_state[f"comparison_payload::{identity}"]
    assert captured_prompts == [payload.prompt]
    assert "config.theta_extpa: 0.2 -> 0.8" in captured_prompts[0]
    txt_export = next(item.data for item in fake_st.downloads if item.mime == "text/plain")
    json_export = json.loads(
        next(item.data for item in fake_st.downloads if item.mime == "application/json")
    )
    assert "config.theta_extpa: 0.2 -> 0.8" in txt_export
    assert "config.theta_extpa: 0.2 -> 0.8" in json_export["config_diff"]


def test_comparison_uses_azure_default_model_when_unconfigured(monkeypatch) -> None:
    monkeypatch.setattr(comparison_module, "st", FakeStreamlit(button_value=False))
    monkeypatch.setattr(comparison_module, "default_model", lambda: None)

    settings = comparison_module._resolve_request_settings("azure-default", provider="azure_openai")

    assert settings["effective_model"] == "gpt-5.4-mini"


def test_render_comparison_llm_panel_passes_azure_provider_config(monkeypatch) -> None:
    fake_st = FakeStreamlit(button_value=True)
    run_key = "run-a-vs-run-b"
    fake_st.session_state[f"{comparison_module._PROVIDER_KEY}::{run_key}"] = "azure_openai"
    fake_st.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::azure_openai"] = (
        "sk-azure-test"
    )
    fake_st.session_state[f"{comparison_module._BASE_URL_KEY}::{run_key}"] = (
        "https://example.openai.azure.com"
    )
    fake_st.session_state[f"{comparison_module._API_VERSION_KEY}::{run_key}"] = "2025-01-01-preview"
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "load_prior_manifest", lambda manifest_data: ({}, None))
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )

    captured: dict[str, Any] = {}

    def fake_compare_runs(**kwargs):
        captured.update(kwargs)
        return (
            "Generated comparison",
            None,
            comparison_module.CompareRunsPayload(
                config_diff="- seed: 1 -> 2",
                metric_catalog_a={"monthly_TE": 0.02},
                metric_catalog_b={"monthly_TE": 0.01},
                prompt="prompt",
                questions="questions",
                prior_manifest_path="prior_manifest.json",
                prior_summary_path="prior.xlsx",
            ),
        )

    monkeypatch.setattr(comparison_module, "compare_runs", fake_compare_runs)

    comparison_module.render_comparison_llm_panel(
        summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
        manifest_data={"previous_run": "prior_manifest.json"},
        run_key=run_key,
    )

    provider_config = captured["provider_config"]
    assert provider_config.provider_name == "azure_openai"
    assert provider_config.credentials["api_key"] == "sk-azure-test"
    assert provider_config.credentials["azure_endpoint"] == "https://example.openai.azure.com"
    assert provider_config.credentials["api_version"] == "2025-01-01-preview"
    assert captured["provider_name"] == "azure_openai"


def test_render_comparison_llm_panel_ignores_stale_azure_fields_for_openai(monkeypatch) -> None:
    fake_st = FakeStreamlit(button_value=True)
    run_key = "run-a-vs-run-b"
    fake_st.session_state[f"{comparison_module._PROVIDER_KEY}::{run_key}"] = "openai"
    fake_st.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::openai"] = "sk-openai-test"
    fake_st.session_state[f"{comparison_module._BASE_URL_KEY}::{run_key}"] = (
        "https://example.openai.azure.com"
    )
    fake_st.session_state[f"{comparison_module._API_VERSION_KEY}::{run_key}"] = "2025-01-01-preview"
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "load_prior_manifest", lambda manifest_data: ({}, None))
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )

    captured_config_kwargs: dict[str, Any] = {}

    def fake_resolve_llm_provider_config(**kwargs):
        captured_config_kwargs.update(kwargs)
        return object()

    monkeypatch.setattr(
        comparison_module, "resolve_llm_provider_config", fake_resolve_llm_provider_config
    )
    monkeypatch.setattr(
        comparison_module,
        "compare_runs",
        lambda **kwargs: (
            "Generated comparison",
            None,
            comparison_module.CompareRunsPayload(
                config_diff="- seed: 1 -> 2",
                metric_catalog_a={"monthly_TE": 0.02},
                metric_catalog_b={"monthly_TE": 0.01},
                prompt="prompt",
                questions="questions",
                prior_manifest_path="prior_manifest.json",
                prior_summary_path="prior.xlsx",
            ),
        ),
    )

    comparison_module.render_comparison_llm_panel(
        summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
        manifest_data={"previous_run": "prior_manifest.json"},
        run_key=run_key,
    )

    assert captured_config_kwargs["provider"] == "openai"
    assert captured_config_kwargs["base_url"] is None
    assert captured_config_kwargs["api_version"] is None


@pytest.mark.parametrize("destination", ["anthropic", "azure_openai"])
def test_comparison_provider_defaults_switches_and_secret_free_exports(
    monkeypatch, socket_connect_guard, destination
):
    import importlib
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    import pa_core.llm.provider as provider_module

    class Prompt:
        @staticmethod
        def from_messages(messages):
            return Prompt()

        def __or__(self, client):
            return client

    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=Prompt)
    )
    core = importlib.import_module("pa_core.llm.compare_runs")
    env = {
        "PA_LLM_PROVIDER": "anthropic",
        "PA_LLM_MODEL": "ambient-model",
        "OPENAI_API_KEY": "synthetic-openai",
        "CLAUDE_API_STRANSKE": "synthetic-anthropic",
        "AZURE_OPENAI_API_KEY": "synthetic-azure",
        "PA_LLM_BASE_URL": (
            "https://synthetic-user@ambient.example.invalid/synthetic-path?q=synthetic-query"
        ),
        "PA_LLM_API_VERSION": "2025-01-01",
    }
    monkeypatch.setattr(comparison_module.st, "secrets", {})
    monkeypatch.delenv("PA_STREAMLIT_API_KEY", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("LANGSMITH_API_KEY", "synthetic-tracing-key")
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2"):
        monkeypatch.delenv(name, raising=False)
    fake = FakeStreamlit(button_value=False)
    run_key = "credential-switch"
    fake.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}"] = "synthetic-legacy-openai"
    monkeypatch.setattr(comparison_module, "st", fake)

    def prior(manifest):
        return {"seed": 0}, None

    monkeypatch.setattr(comparison_module, "load_prior_manifest", prior)
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )
    monkeypatch.setattr(core, "load_prior_manifest", prior)
    monkeypatch.setattr(
        core,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )
    monkeypatch.setattr(core, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(core, "record_fleet_event", lambda *args, **kwargs: None)
    captured = []

    def invoke(_prompt):
        fake.messages.append(("invoke", "comparison"))
        return SimpleNamespace(content="Safe comparison")

    def factory(config):
        fake.messages.append(("client", config.provider_name))
        captured.append(config)
        return SimpleNamespace(invoke=invoke)

    monkeypatch.setattr(provider_module, "create_llm", factory)

    def render(provider, endpoint="https://ambient.example.invalid", *, invokes_client=True):
        fake.messages.clear()
        tracing_env = {
            name: os.environ.get(name)
            for name in (
                "LANGSMITH_API_KEY",
                "LANGSMITH_TRACING",
                "LANGCHAIN_API_KEY",
                "LANGCHAIN_TRACING_V2",
            )
        }
        comparison_module.render_comparison_llm_panel(
            summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
            manifest_data={"seed": 1},
            run_key=run_key,
        )
        button = ("button", "Compare Runs")
        button_index = fake.messages.index(button)
        text = [message for kind, message in fake.messages[:button_index] if kind == "text"]
        assert len(text) == 1
        assert text[0].splitlines() == [
            f"Provider: {provider}",
            "Model: ambient-model",
            f"Endpoint: {endpoint}",
            "LangSmith tracing: configured",
        ]
        warnings = [message for kind, message in fake.messages[:button_index] if kind == "warning"]
        assert any("no-train" in message and "redaction" in message for message in warnings)
        assert all("synthetic-" not in message for message in text + warnings)
        assert all(os.environ.get(name) == value for name, value in tracing_env.items())
        expected_events = [button]
        if invokes_client:
            expected_events.extend([("client", provider), ("invoke", "comparison")])
        assert [
            event for event in fake.messages if event[0] in {"button", "client", "invoke"}
        ] == expected_events

    render("anthropic", invokes_client=False)
    assert captured == []
    assert fake.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::anthropic"] == ""
    fake.button_value = True
    render("anthropic")
    assert fake.session_state[f"{comparison_module._PROVIDER_KEY}::{run_key}"] == "anthropic"
    assert captured[-1].credentials["api_key"] == "synthetic-anthropic"
    assert f"{comparison_module._API_KEY_KEY}::{run_key}" not in fake.session_state
    fake.session_state[f"{comparison_module._PROVIDER_KEY}::{run_key}"] = "openai"
    fake.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::openai"] = (
        "synthetic-typed-openai"
    )
    render("openai")
    assert captured[-1].credentials["api_key"] == "synthetic-typed-openai"
    fake.session_state[f"{comparison_module._PROVIDER_KEY}::{run_key}"] = destination
    expected_origin = "https://ambient.example.invalid"
    if destination == "azure_openai":
        # Azure has no automatic provider key in this dashboard's contract.
        render(destination, invokes_client=False)
        assert len(captured) == 2
        azure_endpoint = "https://azure.example.invalid/synthetic-azure-path#synthetic-fragment"
        expected_origin = "https://azure.example.invalid"
        fake.session_state[f"{comparison_module._BASE_URL_KEY}::{run_key}"] = azure_endpoint
        fake.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::azure_openai"] = (
            "synthetic-azure"
        )
        fake.button_value = False
        render(destination, expected_origin, invokes_client=False)
        assert len(captured) == 2
        fake.button_value = True
    render(destination, expected_origin)
    assert captured[-1].provider_name == destination
    assert (
        captured[-1].credentials["api_key"]
        == env["CLAUDE_API_STRANSKE" if destination == "anthropic" else "AZURE_OPENAI_API_KEY"]
    )
    if destination == "azure_openai":
        assert captured[-1].credentials["azure_endpoint"] == azure_endpoint
        assert captured[-1].credentials["api_version"] == env["PA_LLM_API_VERSION"]
    assert all("synthetic" not in item.data for item in fake.downloads)
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize("submitted", [False, True])
def test_tracing_only_never_constructs_comparison_client(
    monkeypatch, socket_connect_guard, submitted
):
    from dashboard.components import llm_settings

    monkeypatch.setattr(llm_settings, "read_secret", os.environ.get)
    fake = FakeStreamlit(button_value=submitted)
    monkeypatch.setattr(comparison_module, "st", fake)
    monkeypatch.setattr(comparison_module, "load_prior_manifest", lambda manifest: ({}, None))
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )
    calls = []
    monkeypatch.setattr(comparison_module, "compare_runs", lambda **kwargs: calls.append(kwargs))
    tracing_env = {"LANGSMITH_API_KEY": "synthetic-tracing"}
    with patch.dict(os.environ, tracing_env, clear=True):
        comparison_module.render_comparison_llm_panel(
            summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
            manifest_data={},
            run_key="tracing-only",
        )
        assert dict(os.environ) == tracing_env
    button_index = fake.messages.index(("button", "Compare Runs"))
    assert any(
        kind == "text" and "LangSmith tracing: configured" in message
        for kind, message in fake.messages[:button_index]
    )
    assert calls == []
    assert any("No API key found" in message for _, message in fake.messages) is submitted
    assert fake.downloads == []
    assert socket_connect_guard[0] == []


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
def test_comparison_tracing_env_var_input_never_constructs_client_or_leaks_marker(
    monkeypatch, socket_connect_guard, provider, raw_key_input, env_mode
):
    import importlib
    import os
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest import mock

    import pa_core.llm.provider as provider_module
    import pa_core.llm.tracing as tracing

    marker = "synthetic-compare-tracing-marker-2697"
    preexisting_marker = "synthetic-compare-preexisting-langchain-2697"
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)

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

    run_key = f"tracing-var-{provider}-{env_mode}"
    fake = FakeStreamlit(button_value=True)
    fake.session_state[f"{comparison_module._PROVIDER_KEY}::{run_key}"] = provider
    fake.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::{provider}"] = raw_key_input
    if provider == "azure_openai":
        fake.session_state[f"{comparison_module._BASE_URL_KEY}::{run_key}"] = (
            "https://configured-azure.example.invalid"
        )
        fake.session_state[f"{comparison_module._API_VERSION_KEY}::{run_key}"] = "2025-01-01"
    monkeypatch.setattr(comparison_module, "st", fake)

    core = importlib.import_module("pa_core.llm.compare_runs")
    monkeypatch.setattr(comparison_module, "load_prior_manifest", lambda _: ({"seed": 1}, None))
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )
    monkeypatch.setattr(core, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(core, "record_fleet_event", lambda *args, **kwargs: None)

    created_configs: list[Any] = []
    compare_calls: list[dict[str, Any]] = []
    real_compare_runs = core.compare_runs

    def spy_compare_runs(**kwargs: Any) -> Any:
        compare_calls.append(kwargs)
        return real_compare_runs(**kwargs)

    def recording_factory(config: Any) -> Any:
        created_configs.append(config)
        return SimpleNamespace(invoke=lambda _prompt: SimpleNamespace(content="Should not run"))

    monkeypatch.setattr(comparison_module, "compare_runs", spy_compare_runs)
    monkeypatch.setattr(provider_module, "create_llm", recording_factory)

    with mock.patch.dict(sys.modules, {"streamlit": SimpleNamespace(secrets={})}):
        with mock.patch.dict(os.environ, env, clear=True):
            if env_mode == "after_tracing_setup":
                assert tracing.maybe_enable_langsmith_tracing() is True
                assert os.environ["LANGCHAIN_API_KEY"] == marker
            elif env_mode == "both_with_tracing_setup":
                assert tracing.maybe_enable_langsmith_tracing() is True
                assert os.environ["LANGCHAIN_API_KEY"] == preexisting_marker

            comparison_module.render_comparison_llm_panel(
                summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
                manifest_data={"seed": 2},
                run_key=run_key,
            )

    assert created_configs == []
    assert compare_calls == []
    assert any(kind == "error" and "No API key found" in msg for kind, msg in fake.messages)
    assert fake.downloads == []
    for secret in (marker, preexisting_marker):
        assert all(secret not in msg for _, msg in fake.messages)
        assert all(secret not in item.data for item in fake.downloads)
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    ("provider", "raw_key_input", "expected_credential"),
    [
        ("openai", "OPENAI_API_KEY", "synthetic-valid-compare-openai-2697"),
        ("anthropic", "  CLAUDE_API_STRANSKE  ", "synthetic-valid-compare-anthropic-2697"),
        ("azure_openai", "PA_STREAMLIT_API_KEY", "synthetic-valid-compare-azure-2697"),
        ("openai", "  sk-literal-compare-2697  ", "sk-literal-compare-2697"),
    ],
)
def test_comparison_valid_env_ref_and_literal_override_work_with_tracing_enabled(
    monkeypatch, socket_connect_guard, provider, raw_key_input, expected_credential
):
    import importlib
    import os
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest import mock

    import pa_core.llm.provider as provider_module
    import pa_core.llm.tracing as tracing

    class _FakePrompt:
        @staticmethod
        def from_messages(_messages: Any) -> "_FakePrompt":
            return _FakePrompt()

        def __or__(self, client: Any) -> Any:
            return client

    tracing_marker = "synthetic-compare-tracing-only-2697"
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
    monkeypatch.setitem(
        sys.modules, "langchain_core.prompts", SimpleNamespace(ChatPromptTemplate=_FakePrompt)
    )
    env = {
        "LANGSMITH_API_KEY": tracing_marker,
        "OPENAI_API_KEY": "synthetic-valid-compare-openai-2697",
        "CLAUDE_API_STRANSKE": "synthetic-valid-compare-anthropic-2697",
        "PA_STREAMLIT_API_KEY": "synthetic-valid-compare-azure-2697",
        "PA_LLM_BASE_URL": "https://configured-azure.example.invalid",
        "PA_LLM_API_VERSION": "2025-01-01",
    }

    run_key = f"valid-override-compare-{provider}"
    fake = FakeStreamlit(button_value=True)
    fake.session_state[f"{comparison_module._PROVIDER_KEY}::{run_key}"] = provider
    fake.session_state[f"{comparison_module._API_KEY_KEY}::{run_key}::{provider}"] = raw_key_input
    if provider == "azure_openai":
        fake.session_state[f"{comparison_module._BASE_URL_KEY}::{run_key}"] = (
            "https://configured-azure.example.invalid"
        )
        fake.session_state[f"{comparison_module._API_VERSION_KEY}::{run_key}"] = "2025-01-01"
    monkeypatch.setattr(comparison_module, "st", fake)

    core = importlib.import_module("pa_core.llm.compare_runs")
    monkeypatch.setattr(comparison_module, "load_prior_manifest", lambda _: ({"seed": 1}, None))
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )
    monkeypatch.setattr(core, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(core, "record_fleet_event", lambda *args, **kwargs: None)

    created_configs: list[Any] = []

    def recording_factory(config: Any) -> Any:
        created_configs.append(config)
        return SimpleNamespace(invoke=lambda _prompt: SimpleNamespace(content="Safe comparison"))

    monkeypatch.setattr(provider_module, "create_llm", recording_factory)

    with mock.patch.dict(sys.modules, {"streamlit": SimpleNamespace(secrets={})}):
        with mock.patch.dict(os.environ, env, clear=True):
            assert tracing.maybe_enable_langsmith_tracing() is True
            comparison_module.render_comparison_llm_panel(
                summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
                manifest_data={"seed": 2},
                run_key=run_key,
            )

    assert len(created_configs) == 1
    assert created_configs[0].provider_name == provider
    assert created_configs[0].credentials["api_key"] == expected_credential
    assert len(fake.downloads) == 2
    assert {item.mime for item in fake.downloads} == {"text/plain", "application/json"}
    for secret in (tracing_marker, expected_credential):
        assert all(secret not in msg for _, msg in fake.messages)
        assert all(secret not in item.data for item in fake.downloads)
    assert socket_connect_guard[0] == []


def test_comparison_fallback_keeps_display_downloads_and_logs_secret_free(monkeypatch, caplog):
    import importlib
    from contextlib import nullcontext

    backend = importlib.import_module("pa_core.llm.compare_runs")
    fake_st = FakeStreamlit(button_value=True)
    marker = "synthetic-dashboard-secret-2363"
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "default_api_key", lambda provider: marker)
    monkeypatch.setattr(comparison_module, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(comparison_module, "load_prior_manifest", lambda _: ({}, None))
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *a, **k: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )
    monkeypatch.setattr(backend, "load_prior_manifest", lambda _: ({}, None))
    monkeypatch.setattr(
        backend, "load_prior_summary", lambda *a, **k: (pd.DataFrame({"monthly_TE": [0.01]}), None)
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **k: nullcontext())
    monkeypatch.setattr(backend, "record_fleet_event", lambda *a, **k: None)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    def fail(*args, **kwargs):
        raise RuntimeError(f"authentication failed for {marker}")

    monkeypatch.setattr(backend, "_invoke_comparison_llm", fail)
    summary_df = pd.DataFrame({"monthly_TE": [0.02]})
    manifest_data = {"previous_run": "prior.json"}
    with caplog.at_level("WARNING", logger=backend.__name__):
        comparison_module.render_comparison_llm_panel(
            summary_df=summary_df,
            manifest_data=manifest_data,
            run_key="redaction-2363",
        )
    assert any(
        kind == "markdown" and "Run-to-run comparison" in text for kind, text in fake_st.messages
    )
    assert len(fake_st.downloads) == 2
    assert all(marker not in text for _, text in fake_st.messages)
    assert all(marker not in item.data for item in fake_st.downloads)
    assert marker not in caplog.text
    identity = comparison_module._comparison_identity(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key="redaction-2363",
    )
    assert fake_st.session_state[f"comparison_payload::{identity}"].status == "fallback"


def test_comparison_structured_provider_reply_exports_answer_text_only(
    monkeypatch, tmp_path, socket_connect_guard
) -> None:
    pytest.importorskip("langchain_core")
    from contextlib import nullcontext

    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    import pa_core.llm.compare_runs as backend
    from pa_core.llm import provider as llm_provider
    from pa_core.llm.provider import LLMProviderConfig

    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.02]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    expected_answer = "First answer block. Second answer block."
    monkeypatch.setattr(
        llm_provider,
        "create_llm",
        lambda _config: RunnableLambda(
            lambda _: AIMessage(
                content=[
                    {"type": "thinking", "thinking": "Internal reasoning must not appear."},
                    {"type": "text", "text": "First answer block. "},
                    {"type": "text", "text": "Second answer block."},
                ]
            )
        ),
    )
    fake_st = FakeStreamlit(button_value=True)
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "default_api_key", lambda provider: "test-key")
    monkeypatch.setattr(comparison_module, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(
        comparison_module,
        "resolve_llm_provider_config",
        lambda **kwargs: LLMProviderConfig(
            provider_name="openai", credentials={"api_key": "test-key"}
        ),
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **k: nullcontext())
    monkeypatch.setattr(backend, "record_fleet_event", lambda *a, **k: None)

    summary_df = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02], "monthly_CVaR": [-0.03]})
    manifest_data = {"previous_run": str(prior_manifest_path), "seed": 2}
    comparison_module.render_comparison_llm_panel(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key="structured-reply-2704",
    )

    markdowns = [text for kind, text in fake_st.messages if kind == "markdown"]
    assert any(expected_answer in md for md in markdowns)
    assert all("Internal reasoning" not in md for md in markdowns)

    identity = comparison_module._comparison_identity(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key="structured-reply-2704",
    )
    assert identity is not None
    cached = fake_st.session_state["comparison_llm_cache"][identity]
    assert cached.text == expected_answer
    payload = fake_st.session_state[f"comparison_payload::{identity}"]
    assert payload.status == "success"

    txt_export = next(item.data for item in fake_st.downloads if item.mime == "text/plain")
    json_export = json.loads(
        next(item.data for item in fake_st.downloads if item.mime == "application/json")
    )
    assert expected_answer in txt_export
    assert json_export["text"] == expected_answer
    assert "Internal reasoning" not in txt_export
    assert "Internal reasoning" not in json.dumps(json_export)
    assert socket_connect_guard[0] == []


def test_comparison_empty_answer_retry_replaces_fallback(
    monkeypatch, tmp_path, socket_connect_guard
) -> None:
    pytest.importorskip("langchain_core")
    from contextlib import nullcontext

    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    import pa_core.llm.compare_runs as backend
    from pa_core.llm import provider as llm_provider
    from pa_core.llm.provider import LLMProviderConfig

    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.02]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    invoke_count = 0

    def fake_create_llm(_config):
        def invoke(_payload):
            nonlocal invoke_count
            invoke_count += 1
            if invoke_count == 1:
                return AIMessage(content=[{"type": "thinking", "thinking": "No answer text yet."}])
            return AIMessage(content=[{"type": "text", "text": "Recovered comparison narrative."}])

        return RunnableLambda(invoke)

    monkeypatch.setattr(llm_provider, "create_llm", fake_create_llm)
    fake_st = FakeStreamlit(button_value=True)
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "default_api_key", lambda provider: "test-key")
    monkeypatch.setattr(comparison_module, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(
        comparison_module,
        "resolve_llm_provider_config",
        lambda **kwargs: LLMProviderConfig(
            provider_name="openai", credentials={"api_key": "test-key"}
        ),
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **k: nullcontext())
    monkeypatch.setattr(backend, "record_fleet_event", lambda *a, **k: None)

    summary_df = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02], "monthly_CVaR": [-0.03]})
    manifest_data = {"previous_run": str(prior_manifest_path), "seed": 2}
    run_key = "empty-answer-retry-2704"

    comparison_module.render_comparison_llm_panel(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key=run_key,
    )
    identity = comparison_module._comparison_identity(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key=run_key,
    )
    assert identity is not None
    fallback_payload = fake_st.session_state[f"comparison_payload::{identity}"]
    assert fallback_payload.status == "fallback"
    assert fallback_payload.error_category == "empty_llm_response"

    comparison_module.render_comparison_llm_panel(
        summary_df=summary_df,
        manifest_data=manifest_data,
        run_key=run_key,
    )
    assert invoke_count == 2
    recovered_payload = fake_st.session_state[f"comparison_payload::{identity}"]
    assert recovered_payload.status == "success"
    cached = fake_st.session_state["comparison_llm_cache"][identity]
    assert cached.text == "Recovered comparison narrative."
    assert socket_connect_guard[0] == []


def test_comparison_missing_extra_labels_fallback_and_keeps_offline_output(monkeypatch) -> None:
    fake_st = FakeStreamlit(button_value=True)
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "load_prior_manifest", lambda _: ({}, None))
    monkeypatch.setattr(
        comparison_module,
        "load_prior_summary",
        lambda *args, **kwargs: (pd.DataFrame({"monthly_TE": [0.01]}), None),
    )
    monkeypatch.setattr(comparison_module, "resolve_llm_provider_config", lambda **kwargs: object())
    monkeypatch.setattr(
        comparison_module,
        "compare_runs",
        lambda **kwargs: (
            "Offline comparison remains available.",
            None,
            comparison_module.CompareRunsPayload(
                config_diff="- seed: 1 -> 2",
                metric_catalog_a={},
                metric_catalog_b={},
                prompt="prompt",
                questions="questions",
                prior_manifest_path="prior.json",
                prior_summary_path="prior.xlsx",
                status="fallback",
                error_category="ModuleNotFoundError",
            ),
        ),
    )

    comparison_module.render_comparison_llm_panel(
        summary_df=pd.DataFrame({"monthly_TE": [0.02]}),
        manifest_data={"previous_run": "prior.json"},
        run_key="missing-extra",
    )

    assert any(
        kind == "markdown" and "Offline comparison remains available" in text
        for kind, text in fake_st.messages
    )
    assert any(
        kind == "caption" and "fallback (ModuleNotFoundError)" in text
        for kind, text in fake_st.messages
    )
    assert any(
        kind == "info" and "install .[llm]" in text.lower() for kind, text in fake_st.messages
    )
    assert len(fake_st.downloads) == 2
    json_download = next(item for item in fake_st.downloads if item.mime == "application/json")
    assert '"status": "fallback"' in json_download.data
    assert '"error_category": "ModuleNotFoundError"' in json_download.data


def test_comparison_cache_identity_follows_parameter_matched_prior_row(
    monkeypatch, tmp_path
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as backend
    from dashboard.components import llm_settings

    results_module = runpy.run_path(str(Path("dashboard/pages/4_Results.py")))
    render_comparison_panel = results_module["_render_comparison_panel"]

    fake_st = FakeStreamlit(button_value=True)
    render_comparison_panel.__globals__["st"] = fake_st
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(
        llm_settings,
        "read_secret",
        {"PA_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "synthetic-openai-secret"}.get,
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(backend, "record_fleet_event", lambda *args, **kwargs: None)

    calls: list[str] = []
    monkeypatch.setattr(
        backend,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: calls.append(prompt) or f"Narrative #{len(calls)}",
    )

    current_output = tmp_path / "CurrentSweep.xlsx"
    prior_output = tmp_path / "PriorSweep.xlsx"
    prior_manifest_path = tmp_path / "prior_manifest.json"

    current_summary = pd.DataFrame(
        {
            "Agent": ["Total", "Total"],
            "Combination": ["Run0", "Run1"],
            "theta_extpa": [0.0, 1.0],
            "monthly_TE": [0.011, 0.025],
            "monthly_CVaR": [-0.031, -0.055],
        }
    )
    prior_summary_v1 = pd.DataFrame(
        {
            "Agent": ["Total", "Total"],
            "Combination": ["Run0", "Run1"],
            "theta_extpa": [1.0, 0.0],
            "monthly_TE": [0.025, 0.011],
            "monthly_CVaR": [-0.055, -0.031],
        }
    )
    # Change only prior Run1 (the parameter-matched row for current Run0); leave Run0 identical.
    prior_summary_v2 = pd.DataFrame(
        {
            "Agent": ["Total", "Total"],
            "Combination": ["Run0", "Run1"],
            "theta_extpa": [1.0, 0.0],
            "monthly_TE": [0.025, 0.019],
            "monthly_CVaR": [-0.055, -0.049],
        }
    )

    current_manifest = {
        "seed": 42,
        "run_name": "current-sweep",
        "config": {
            "sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [0.0, 1.0]}}}
        },
        "cli_args": {"output": str(current_output)},
        "previous_run": str(prior_manifest_path),
    }
    prior_manifest = {
        "git_commit": "test",
        "timestamp": "2026-01-01T00:00:00+00:00",
        "seed": 42,
        "run_name": "prior-sweep",
        "config": {
            "sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [1.0, 0.0]}}}
        },
        "data_files": {"data/index.csv": "hash"},
        "cli_args": {"output": str(prior_output), "n_sims": 100, "index": "data/index.csv"},
    }
    prior_manifest_path.write_text(json.dumps(prior_manifest))
    current_summary.to_excel(current_output, sheet_name="Summary", index=False)

    id_v1 = comparison_module._comparison_identity(
        summary_df=current_summary,
        manifest_data=current_manifest,
        run_key="param-cache",
        prior_summary_df=prior_summary_v1,
        prior_manifest_data=prior_manifest,
        combination="Run0",
    )
    id_v2 = comparison_module._comparison_identity(
        summary_df=current_summary,
        manifest_data=current_manifest,
        run_key="param-cache",
        prior_summary_df=prior_summary_v2,
        prior_manifest_data=prior_manifest,
        combination="Run0",
    )
    assert id_v1 is not None and id_v2 is not None
    assert id_v1 != id_v2

    # End-to-end through Results page _render_comparison_panel:
    prior_summary_v1.to_excel(prior_output, sheet_name="Summary", index=False)
    chosen_v1 = results_module["_resolve_chosen_prior_run"](prior_manifest_path)
    assert (
        chosen_v1 is not None and chosen_v1.manifest is not None and chosen_v1.summary is not None
    )
    render_comparison_panel(
        summary=current_summary,
        manifest_data=current_manifest,
        xlsx=str(current_output),
        combination="Run0",
        chosen_prior=chosen_v1,
        render_panel=comparison_module.render_comparison_llm_panel,
    )
    assert len(calls) == 1
    assert any(kind == "markdown" and "Narrative #1" in text for kind, text in fake_st.messages)

    # Mutate prior Run1 metrics on disk while keeping prior Run0 and both manifests unchanged.
    prior_summary_v2.to_excel(prior_output, sheet_name="Summary", index=False)
    chosen_v2 = results_module["_resolve_chosen_prior_run"](prior_manifest_path)
    assert (
        chosen_v2 is not None and chosen_v2.manifest is not None and chosen_v2.summary is not None
    )
    fake_st.messages.clear()
    fake_st.downloads.clear()
    render_comparison_panel(
        summary=current_summary,
        manifest_data=current_manifest,
        xlsx=str(current_output),
        combination="Run0",
        chosen_prior=chosen_v2,
        render_panel=comparison_module.render_comparison_llm_panel,
    )
    assert len(calls) == 2
    assert any(kind == "markdown" and "Narrative #2" in text for kind, text in fake_st.messages)
    json_data = json.loads(
        next(item.data for item in fake_st.downloads if item.mime == "application/json")
    )
    assert json_data["combination"] == "Run0"
    assert json_data["prior_combination"] == "Run1"
    assert json_data["metric_catalog_b"]["monthly_TE"] == pytest.approx(0.019)


def test_resolve_prior_inputs_loads_explicit_manifest_path_without_snapshot(tmp_path) -> None:
    runs_root = tmp_path / "runs"
    prior_a_dir = runs_root / "prior_a"
    prior_b_dir = runs_root / "prior_b"
    for directory in (prior_a_dir, prior_b_dir):
        directory.mkdir(parents=True)

    prior_b_output = prior_b_dir / "prior_b.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.05]}).to_excel(
        prior_b_output, sheet_name="Summary", index=False
    )
    prior_a_manifest_path = prior_a_dir / "manifest.json"
    prior_b_manifest_path = prior_b_dir / "manifest.json"
    prior_a_manifest_path.write_text(json.dumps({"seed": 1}))
    prior_b_manifest_path.write_text(
        json.dumps(
            {
                "cli_args": {"output": "prior_b.xlsx"},
                "artifact_paths": {"output": "prior_b.xlsx"},
                "seed": 2,
            }
        )
    )

    prior_manifest, prior_summary, resolved_path = comparison_module._resolve_prior_inputs(
        {"previous_run": str(prior_a_manifest_path), "seed": 9},
        prior_manifest_path=prior_b_manifest_path,
    )

    assert resolved_path == prior_b_manifest_path
    assert prior_manifest is not None
    assert prior_manifest["seed"] == 2
    assert prior_summary is not None
    assert float(prior_summary.loc[prior_summary["Agent"] == "Total", "monthly_TE"].iloc[0]) == (
        pytest.approx(0.05)
    )
