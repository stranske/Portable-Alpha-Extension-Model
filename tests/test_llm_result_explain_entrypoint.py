"""Contract tests for pa_core.llm.result_explain entrypoint."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from pa_core.llm.result_explain import explain_results_details


def test_explain_results_details_returns_expected_tuple_contract():
    df = pd.DataFrame(
        {
            "monthly_TE": [0.02, 0.03],
            "monthly_CVaR": [-0.05, -0.04],
            "Agent": ["A", "B"],
        }
    )
    manifest = {"seed": 42, "cli_args": {"output": "results.xlsx", "n_sims": 1000}}

    text, trace_url, payload = explain_results_details(df, manifest)

    assert isinstance(text, str)
    assert len(text) > 0
    assert trace_url is None
    assert isinstance(payload, dict)
    assert payload["analysis_output"]["rows"] == 2
    assert payload["analysis_output"]["columns"] == ["monthly_TE", "monthly_CVaR", "Agent"]
    assert payload["analysis_output"]["manifest_highlights"]["seed"] == 42
    assert payload["analysis_output"]["manifest_highlights"]["cli_output"] == "results.xlsx"
    assert payload["analysis_output"]["manifest_highlights"]["cli_n_sims"] == 1000
    assert "LLM configuration is required" in text


def test_explain_results_details_accepts_missing_manifest():
    df = pd.DataFrame({"metric": [1.0, 2.0, 3.0]})

    text, trace_url, payload = explain_results_details(df, None)

    assert isinstance(text, str)
    assert trace_url is None
    assert payload["analysis_output"]["manifest_highlights"] == {}
    assert payload["analysis_output"]["basic_statistics"]["metric"]["mean"] == pytest.approx(2.0)


def test_explain_results_details_rejects_non_dataframe():
    with pytest.raises(TypeError, match="details_df must be a pandas DataFrame"):
        explain_results_details({"not": "a dataframe"})


def test_explain_results_details_extracts_summary_metric_catalog():
    summary_df = pd.DataFrame(
        {
            "Agent": ["A", "B", "Total"],
            "monthly_TE": [0.01, 0.03, 0.05],
            "TrackingErr": [0.02, 0.04, 0.06],
            "monthly_CVaR": [-0.05, -0.07, -0.09],
            "monthly_BreachProb": [0.10, 0.20, 0.40],
            "label": ["A", "B", "C"],
        }
    )

    _, _, payload = explain_results_details(summary_df, manifest=None)

    catalog = payload["metric_catalog"]
    # Main's _build_metric_catalog returns {metric_key: {metric, label, value, column}}
    # Values come from the Total row, not the column mean.
    assert catalog["tracking_error"]["value"] == pytest.approx(0.05)
    assert catalog["cvar"]["value"] == pytest.approx(-0.09)
    assert catalog["breach_probability"]["value"] == pytest.approx(0.40)


def _two_combination_explain_summary(*, reverse: bool = False) -> pd.DataFrame:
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


def test_explain_results_details_binds_combination_invariantly_across_row_orders(monkeypatch):
    from types import SimpleNamespace

    import pa_core.llm.result_explain as result_explain
    from pa_core.llm.provider import LLMProviderConfig

    prompts: list[str] = []
    fleet_events: list[object] = []

    class _RecordingLLM:
        def invoke(self, prompt: str):
            prompts.append(prompt)
            return SimpleNamespace(content="Recorded explanation")

    monkeypatch.setattr(result_explain, "create_llm", lambda _cfg: _RecordingLLM())
    monkeypatch.setattr(result_explain, "record_fleet_event", fleet_events.append)

    cfg = LLMProviderConfig(
        provider_name="openai",
        credentials={"api_key": "sk-test"},
        model_name="gpt-4o-mini",
    )
    manifest = {"seed": 42, "run_name": "sweep-explain"}

    forward = _two_combination_explain_summary(reverse=False)
    reversed_df = _two_combination_explain_summary(reverse=True)

    _, _, payload_fwd = result_explain.explain_results_details(
        forward,
        manifest,
        combination="Run1",
        llm_config=cfg,
        tracing_enabled=False,
    )
    _, _, payload_rev = result_explain.explain_results_details(
        reversed_df,
        manifest,
        combination="Run1",
        llm_config=cfg,
        tracing_enabled=False,
    )

    assert len(prompts) == 2
    assert prompts[0] == prompts[1]
    assert '"combination": "Run1"' in prompts[0]
    assert "0.006346" in prompts[0]
    assert "0.005798" not in prompts[0]
    assert payload_fwd["combination"] == "Run1"
    assert payload_rev["combination"] == "Run1"
    assert payload_fwd["metric_catalog"]["tracking_error"]["combination"] == "Run1"
    assert payload_fwd["metric_catalog"]["tracking_error"]["value"] == pytest.approx(0.006346)
    assert payload_rev["metric_catalog"]["tracking_error"]["value"] == pytest.approx(0.006346)
    assert len(fleet_events) == 2
    assert all(event.extra["combination"] == "Run1" for event in fleet_events)
    assert all(event.metric_delta is None for event in fleet_events)

    # Selecting the other combination switches the extracted Total metrics and prompt identity.
    _, _, payload_run0 = result_explain.explain_results_details(
        reversed_df,
        manifest,
        combination="Run0",
        llm_config=cfg,
        tracing_enabled=False,
    )
    assert payload_run0["combination"] == "Run0"
    assert payload_run0["metric_catalog"]["tracking_error"]["value"] == pytest.approx(0.005798)
    assert '"combination": "Run0"' in prompts[2]
    assert "0.005798" in prompts[2]
    assert "0.006346" not in prompts[2]


@pytest.mark.parametrize(
    ("combination", "expected_category"),
    [(None, "ambiguous_combination"), ("Run99", "missing_combination")],
)
@pytest.mark.parametrize("fleet_status", ["withheld", "no_secret"])
def test_explain_results_details_withholds_when_combination_ambiguous_or_missing(
    monkeypatch, tmp_path, combination, expected_category, fleet_status
):
    from types import SimpleNamespace

    import pa_core.llm.result_explain as result_explain
    from pa_core.llm.provider import LLMProviderConfig

    prompts: list[str] = []
    fleet_events: list[result_explain.FleetContext] = []
    fleet_path = tmp_path / "fleet.ndjson"
    record_fleet_event = result_explain.record_fleet_event

    def capture_fleet_event(context: result_explain.FleetContext) -> None:
        fleet_events.append(context)
        record_fleet_event(context, path=fleet_path)

    class _RecordingLLM:
        def invoke(self, prompt: str):
            prompts.append(prompt)
            return SimpleNamespace(content="SHOULD NOT RUN")

    monkeypatch.setattr(result_explain, "create_llm", lambda _cfg: _RecordingLLM())
    monkeypatch.setattr(result_explain, "record_fleet_event", capture_fleet_event)
    if fleet_status == "withheld":
        monkeypatch.setenv("LANGSMITH_API_KEY", "synthetic-tracing")
    else:
        monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    cfg = LLMProviderConfig(
        provider_name="openai",
        credentials={"api_key": "sk-test"},
        model_name="gpt-4o-mini",
    )

    text, trace_url, payload = result_explain.explain_results_details(
        _two_combination_explain_summary(reverse=False),
        {"seed": 42, "run_name": "sweep-ambiguous"},
        combination=combination,
        llm_config=cfg,
        tracing_enabled=False,
    )

    assert prompts == []
    assert trace_url is None
    assert text.startswith("Explanation withheld:")
    assert "Run0" in text and "Run1" in text
    assert payload["status"] == "withheld"
    assert payload["error_category"] == expected_category
    assert payload["metric_catalog"] == {}
    assert payload["available_combinations"] == ["Run0", "Run1"]
    assert len(fleet_events) == 1
    assert fleet_events[0].validation_status == "withheld"
    assert fleet_events[0].error_category == expected_category
    assert fleet_events[0].metric_delta is None
    assert fleet_events[0].prompt_hash is None
    record = json.loads(fleet_path.read_text(encoding="utf-8").splitlines()[-1])
    assert record["status"] == fleet_status
    assert record["domain"]["validation_status"] == "withheld"
    assert record["domain"]["metric_delta"] is None


def test_explain_results_details_metric_catalog_handles_missing_and_null_columns():
    summary_df = pd.DataFrame(
        {
            "Agent": ["Total", "Base"],
            "monthly_TE": [None, None],
            "monthly_BreachProb": [0.05, None],
            "non_numeric": ["x", "y"],
        }
    )

    _, _, payload = explain_results_details(summary_df, manifest=None)

    catalog = payload["metric_catalog"]
    assert "tracking_error" not in catalog
    assert "cvar" not in catalog
    assert catalog["breach_probability"]["value"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "summary_df",
    [
        pd.DataFrame(
            {
                "monthly_TE": [0.02, 0.04],
                "monthly_CVaR": [-0.05, -0.07],
                "monthly_BreachProb": [0.10, 0.20],
            }
        ),
        pd.DataFrame(
            {
                "Agent": ["Base", "ExternalPA"],
                "monthly_TE": [0.02, 0.04],
                "monthly_CVaR": [-0.05, -0.07],
                "monthly_BreachProb": [0.10, 0.20],
            }
        ),
    ],
    ids=["no_agent_column", "no_total_row"],
)
def test_explain_results_details_metric_catalog_omits_metrics_without_total_row(summary_df):
    # Without a Total row there is no portfolio metric; sleeve rows must not be averaged.
    _, _, payload = explain_results_details(summary_df, manifest=None)

    assert payload["metric_catalog"] == {}
