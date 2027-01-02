"""Tests for pa_core.llm.compare_runs helpers."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from dashboard.components import llm_settings
from pa_core.llm import result_explain
from pa_core.llm.compare_runs import (
    _invoke_comparison_llm,
    build_metric_catalog,
    compare_runs,
    format_config_diff,
    load_prior_manifest,
    load_prior_summary,
)
from pa_core.llm.provider import LLMProviderConfig
from pa_core.manifest import ManifestWriter


def test_load_prior_manifest_reads_previous_run_file(tmp_path):
    prev_manifest = {"seed": 99, "cli_args": {"output": "old.xlsx"}}
    prev_manifest_path = tmp_path / "previous-manifest.json"
    prev_manifest_path.write_text(json.dumps(prev_manifest))

    loaded, path = load_prior_manifest({"previous_run": str(prev_manifest_path)})

    assert loaded == prev_manifest
    assert path == prev_manifest_path


def test_load_prior_manifest_returns_none_when_previous_run_missing():
    loaded, path = load_prior_manifest({"seed": 7})

    assert loaded is None
    assert path is None


def test_load_prior_manifest_returns_path_when_file_missing(tmp_path):
    missing_path = tmp_path / "does-not-exist.json"

    loaded, path = load_prior_manifest({"previous_run": str(missing_path)})

    assert loaded is None
    assert path == missing_path


def test_load_prior_summary_reads_previous_output(tmp_path):
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"monthly_TE": [0.02], "monthly_CVaR": [-0.03]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest = {"cli_args": {"output": str(prior_output)}}

    loaded, path = load_prior_summary(prior_manifest)

    assert isinstance(loaded, pd.DataFrame)
    assert path == prior_output
    assert "monthly_TE" in loaded.columns


def test_load_prior_summary_resolves_output_relative_to_manifest(tmp_path):
    run_dir = tmp_path / "prior-run"
    run_dir.mkdir()
    prior_output = run_dir / "prior.xlsx"
    pd.DataFrame({"monthly_TE": [0.02], "monthly_CVaR": [-0.03]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = run_dir / "manifest.json"
    prior_manifest_path.write_text(json.dumps({"cli_args": {"output": "prior.xlsx"}}))
    prior_manifest = {"cli_args": {"output": "prior.xlsx"}}

    loaded, path = load_prior_summary(prior_manifest, manifest_path=prior_manifest_path)

    assert isinstance(loaded, pd.DataFrame)
    assert path == prior_output
    assert loaded["monthly_TE"].iloc[0] == 0.02


def test_format_config_diff_includes_seed_cli_and_wizard_changes():
    current_manifest = {
        "seed": 11,
        "cli_args": {"capital": 1000000, "distribution": "gaussian"},
        "wizard_config": {"risk": {"cvar_limit": 0.07}},
    }
    prior_manifest = {
        "seed": 7,
        "cli_args": {"capital": 750000, "distribution": "student_t"},
        "wizard_config": {"risk": {"cvar_limit": 0.09}},
    }

    text = format_config_diff(current_manifest, prior_manifest)

    assert "seed" in text
    assert "cli_args.capital" in text
    assert "wizard_config.risk.cvar_limit" in text


def test_format_config_diff_reports_no_differences_when_manifests_match():
    manifest = {
        "seed": 7,
        "cli_args": {"capital": 750000, "distribution": "student_t"},
        "wizard_config": {"risk": {"cvar_limit": 0.09}},
        "config": {"nested": {"theta_extpa": 0.2}},
    }

    text = format_config_diff(manifest, manifest)

    assert text == "No config differences detected."


def test_format_config_diff_compares_manifest_writer_config_snapshots(tmp_path):
    def write_manifest(name: str, snapshot: str) -> dict[str, object]:
        config_path = tmp_path / f"{name}.yaml"
        config_path.write_text(snapshot)
        manifest_path = tmp_path / f"{name}.json"
        ManifestWriter(manifest_path).write(
            config_path=config_path,
            data_files=[],
            seed=17,
            cli_args={"output": f"{name}.xlsx"},
        )
        return json.loads(manifest_path.read_text())

    prior = write_manifest("prior", "theta_extpa: 0.2\n")
    current = write_manifest("current", "theta_extpa: 0.8\n")

    text = format_config_diff(current, prior)

    assert "config.theta_extpa: 0.2 -> 0.8" in text


def test_format_config_diff_sorts_nested_config_changes_and_preserves_missing_vs_null():
    current_manifest = {
        "config": {
            "alpha": {"added": None, "shared": 2},
            "zeta": {"stable": True},
        }
    }
    prior_manifest = {
        "config": {
            "alpha": {"removed": None, "shared": 1},
            "zeta": {"stable": True},
        }
    }

    lines = format_config_diff(current_manifest, prior_manifest).splitlines()

    assert lines == [
        "- config.alpha.added: <missing> -> None",
        "- config.alpha.removed: None -> <missing>",
        "- config.alpha.shared: 1 -> 2",
    ]


def test_format_config_diff_preserves_empty_mapping_additions_and_removals():
    current_manifest = {"config": {"added": {}, "stable": {"value": 1}}}
    prior_manifest = {"config": {"removed": {}, "stable": {"value": 1}}}

    lines = format_config_diff(current_manifest, prior_manifest).splitlines()

    assert lines == [
        "- config.added: <missing> -> {}",
        "- config.removed: {} -> <missing>",
    ]


def test_format_config_diff_keeps_literal_dot_keys_distinct_from_nested_paths():
    current_manifest = {"config": {"a.b": 3, "a": {"b": 4}}}
    prior_manifest = {"config": {"a.b": 1, "a": {"b": 2}}}

    lines = format_config_diff(current_manifest, prior_manifest).splitlines()

    assert lines == [
        "- config.a.b: 2 -> 4",
        '- config["a.b"]: 1 -> 3',
    ]


def test_format_config_diff_empty_root_reports_only_changed_child_paths():
    empty = {"config": {}}
    populated = {"config": {"theta_extpa": 0.8}}

    assert format_config_diff(populated, empty) == "- config.theta_extpa: <missing> -> 0.8"
    assert format_config_diff(empty, populated) == "- config.theta_extpa: 0.8 -> <missing>"


def test_format_config_diff_skips_config_for_legacy_non_mapping_snapshot():
    current_manifest = {"seed": 7, "cli_args": {"capital": 2}, "config": "unavailable"}
    prior_manifest = {"seed": 7, "cli_args": {"capital": 1}, "config": {"theta_extpa": 0.2}}

    text = format_config_diff(current_manifest, prior_manifest)

    assert text == "- cli_args.capital: 1 -> 2"


def test_format_config_diff_handles_missing_manifest_inputs():
    text = format_config_diff(None, {"seed": 1})

    assert text == "No config differences available."


def test_format_config_diff_includes_wizard_add_and_remove_paths():
    current_manifest = {"wizard_inputs": {"alpha": {"limit": 0.2}, "beta": {"enabled": True}}}
    prior_manifest = {"wizard_inputs": {"alpha": {"limit": 0.1}, "gamma": {"enabled": False}}}

    text = format_config_diff(current_manifest, prior_manifest)

    assert "wizard_inputs.alpha.limit" in text
    assert "wizard_inputs.beta.enabled" in text
    assert "wizard_inputs.gamma.enabled" in text


def test_build_metric_catalog_extracts_supported_metrics():
    # Values come from the Total row only; sleeve rows must not be averaged in.
    df = pd.DataFrame(
        {
            "Agent": ["Base", " total "],
            "monthly_TE": [0.02, 0.03],
            "TrackingErr": [0.01, 0.02],
            "monthly_CVaR": [-0.04, -0.06],
            "monthly_BreachProb": [0.1, 0.2],
            "other": ["a", "b"],
        }
    )

    catalog = build_metric_catalog(df)

    assert catalog == {
        "monthly_TE": 0.03,
        "TrackingErr": 0.02,
        "monthly_CVaR": -0.06,
        "monthly_BreachProb": 0.2,
    }


def test_build_metric_catalog_without_total_row_omits_metrics():
    sleeves_only = pd.DataFrame(
        {
            "Agent": ["Base", "ExternalPA"],
            "monthly_TE": [0.02, 0.03],
            "monthly_CVaR": [-0.04, -0.06],
        }
    )
    unlabeled = pd.DataFrame({"monthly_TE": [0.02, 0.03], "monthly_CVaR": [-0.04, -0.06]})

    assert build_metric_catalog(sleeves_only) == {}
    assert build_metric_catalog(unlabeled) == {}


def _split_sleeve_summary(sleeve_rows: list[dict[str, object]]) -> pd.DataFrame:
    total = {
        "Agent": "Total",
        "monthly_TE": 0.04,
        "monthly_CVaR": -0.09,
        "monthly_BreachProb": 0.12,
    }
    return pd.DataFrame([*sleeve_rows, total])


def test_metric_catalog_uses_total_row():
    # Identical Total paths: one full sleeve vs. the same exposure split into two
    # half sleeves. Half sleeves carry roughly half the sleeve-level TE/CVaR, so any
    # sleeve averaging would move the reported portfolio metric.
    one_sleeve = _split_sleeve_summary(
        [
            {
                "Agent": "ExternalPA",
                "monthly_TE": 0.04,
                "monthly_CVaR": -0.09,
                "monthly_BreachProb": 0.12,
            }
        ]
    )
    two_half_sleeves = _split_sleeve_summary(
        [
            {
                "Agent": "ExternalPA_A",
                "monthly_TE": 0.02,
                "monthly_CVaR": -0.045,
                "monthly_BreachProb": 0.03,
            },
            {
                "Agent": "ExternalPA_B",
                "monthly_TE": 0.02,
                "monthly_CVaR": -0.045,
                "monthly_BreachProb": 0.03,
            },
        ]
    )
    expected = {"monthly_TE": 0.04, "monthly_CVaR": -0.09, "monthly_BreachProb": 0.12}

    assert build_metric_catalog(one_sleeve) == expected
    assert build_metric_catalog(two_half_sleeves) == expected

    explain_one = result_explain._build_metric_catalog(one_sleeve)
    explain_two = result_explain._build_metric_catalog(two_half_sleeves)
    for metric_key, column in (
        ("tracking_error", "monthly_TE"),
        ("cvar", "monthly_CVaR"),
        ("breach_probability", "monthly_BreachProb"),
    ):
        assert explain_one[metric_key]["value"] == expected[column]
        assert explain_two[metric_key]["value"] == expected[column]

    missing_total = two_half_sleeves[two_half_sleeves["Agent"] != "Total"]
    assert build_metric_catalog(missing_total) == {}
    assert result_explain._build_metric_catalog(missing_total) == {}
    no_agent_column = missing_total.drop(columns=["Agent"])
    assert build_metric_catalog(no_agent_column) == {}
    assert result_explain._build_metric_catalog(no_agent_column) == {}


def _two_combination_sweep_summary(*, reverse: bool = False) -> pd.DataFrame:
    run0 = [
        {
            "Agent": "Base",
            "Combination": "Run0",
            "terminal_AnnReturn": 0.0500,
            "monthly_TE": 0.0,
            "monthly_CVaR": -0.0250,
            "monthly_BreachProb": 0.0,
        },
        {
            "Agent": "Total",
            "Combination": "Run0",
            "terminal_AnnReturn": 0.0620,
            "monthly_TE": 0.005798,
            "monthly_CVaR": -0.0310,
            "monthly_BreachProb": 0.0125,
        },
    ]
    run1 = [
        {
            "Agent": "Base",
            "Combination": "Run1",
            "terminal_AnnReturn": 0.0500,
            "monthly_TE": 0.0,
            "monthly_CVaR": -0.0250,
            "monthly_BreachProb": 0.0,
        },
        {
            "Agent": "Total",
            "Combination": "Run1",
            "terminal_AnnReturn": 0.0840,
            "monthly_TE": 0.006346,
            "monthly_CVaR": -0.0440,
            "monthly_BreachProb": 0.017917,
        },
    ]
    return pd.DataFrame(run1 + run0 if reverse else run0 + run1)


def test_build_metric_catalog_binds_selected_combination_and_rejects_ambiguity():
    forward = _two_combination_sweep_summary(reverse=False)
    reversed_df = _two_combination_sweep_summary(reverse=True)

    run0_expected = {
        "monthly_TE": 0.005798,
        "monthly_CVaR": -0.0310,
        "monthly_BreachProb": 0.0125,
    }
    run1_expected = {
        "monthly_TE": 0.006346,
        "monthly_CVaR": -0.0440,
        "monthly_BreachProb": 0.017917,
    }

    assert build_metric_catalog(forward, combination="Run0") == pytest.approx(run0_expected)
    assert build_metric_catalog(reversed_df, combination="Run0") == pytest.approx(run0_expected)
    assert build_metric_catalog(forward, combination="Run1") == pytest.approx(run1_expected)
    assert build_metric_catalog(reversed_df, combination="Run1") == pytest.approx(run1_expected)
    assert build_metric_catalog(forward) == {}
    assert build_metric_catalog(forward, combination="Run99") == {}


@pytest.mark.parametrize("selected", ["Run0", "Run1"])
def test_compare_runs_reordered_two_combination_summaries_show_zero_delta(
    monkeypatch, tmp_path, selected
):
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_runs_module

    forward = _two_combination_sweep_summary(reverse=False)
    reversed_df = _two_combination_sweep_summary(reverse=True)
    prior_manifest = {"seed": 42, "config": {"active_share": [0.2, 0.8]}, "cli_args": {}}
    current_manifest = {"seed": 42, "config": {"active_share": [0.2, 0.8]}, "cli_args": {}}

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []

    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "Zero-delta comparison",
    )

    text, trace_url, payload = compare_runs_module.compare_runs(
        current_summary=forward,
        current_manifest=current_manifest,
        prior_summary=reversed_df,
        prior_manifest=prior_manifest,
        combination=selected,
        questions="Did risk change?",
        provider_name="openai",
        model_name="gpt-4o-mini",
    )

    assert text == "Zero-delta comparison"
    assert trace_url is None
    assert payload.status == "success"
    assert payload.combination == selected
    assert payload.prior_combination == selected
    assert payload.metric_catalog_a == payload.metric_catalog_b
    assert len(recorded_prompts) == 1
    assert recorded_prompts[0] == payload.prompt
    assert f'"combination": "{selected}"' in recorded_prompts[0]
    assert len(fleet_events) == 1
    assert fleet_events[0].metric_delta == pytest.approx(0.0)
    assert fleet_events[0].extra["combination"] == selected
    assert fleet_events[0].extra["prior_combination"] == selected

    # Heuristic fallback also reports zero delta and labels the selected combination.
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    fallback_text, _, fallback_payload = compare_runs_module.compare_runs(
        current_summary=forward,
        current_manifest=current_manifest,
        prior_summary=reversed_df,
        prior_manifest=prior_manifest,
        combination=selected,
        questions="Did risk change?",
    )
    assert fallback_payload.status == "fallback"
    assert f"Combination: {selected}" in fallback_text
    assert "delta=+0.0000%" in fallback_text
    assert fleet_events[-1].metric_delta == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("selected", "expected_prior"),
    [("Run0", "Run1"), ("Run1", "Run0")],
)
def test_compare_runs_reversed_real_sweep_grid_matches_by_parameter_point(
    monkeypatch, selected: str, expected_prior: str
) -> None:
    """Two identical real sweeps with reversed grid order must match by parameter point."""
    from contextlib import nullcontext
    from pathlib import Path

    import pa_core.llm.compare_runs as compare_runs_module
    from pa_core.config import ModelConfig, SweepConfig, SweepParameter
    from pa_core.data import load_index_returns
    from pa_core.reporting.sweep_excel import consolidate_sweep_summary
    from pa_core.sweep import SweepRunner

    repo_root = Path(__file__).resolve().parents[1]
    idx_series = load_index_returns(str(repo_root / "data" / "sp500tr_fred_divyield.csv"))
    base_kwargs: dict[str, object] = {
        "N_SIMULATIONS": 100,
        "N_MONTHS": 24,
        "financing_mode": "broadcast",
        "external_pa_capital": 400.0,
        "internal_pa_capital": 600.0,
        "active_ext_capital": 0.0,
    }
    cfg_forward = ModelConfig(
        **base_kwargs,
        sweep=SweepConfig(
            method="grid",
            parameters={"theta_extpa": SweepParameter(values=[0.0, 1.0])},
        ),
    )
    cfg_reversed = ModelConfig(
        **base_kwargs,
        sweep=SweepConfig(
            method="grid",
            parameters={"theta_extpa": SweepParameter(values=[1.0, 0.0])},
        ),
    )

    current_summary = consolidate_sweep_summary(SweepRunner(cfg_forward, idx_series, seed=42).run())
    prior_summary = consolidate_sweep_summary(SweepRunner(cfg_reversed, idx_series, seed=42).run())
    current_manifest = {
        "seed": 42,
        "config": {
            "sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [0.0, 1.0]}}}
        },
    }
    prior_manifest = {
        "seed": 42,
        "config": {
            "sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [1.0, 0.0]}}}
        },
    }

    # Sanity check: the two parameter points really have distinct Total metrics.
    run0_metrics = build_metric_catalog(current_summary, combination="Run0")
    run1_metrics = build_metric_catalog(current_summary, combination="Run1")
    assert run0_metrics != run1_metrics

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "Matched parameter comparison",
    )

    text, trace_url, payload = compare_runs_module.compare_runs(
        current_summary=current_summary,
        current_manifest=current_manifest,
        prior_summary=prior_summary,
        prior_manifest=prior_manifest,
        combination=selected,
        questions="Did risk change?",
        provider_name="openai",
        model_name="gpt-4o-mini",
    )

    assert text == "Matched parameter comparison"
    assert trace_url is None
    assert payload.status == "success"
    assert payload.combination == selected
    assert payload.prior_combination == expected_prior
    assert payload.metric_catalog_a == pytest.approx(payload.metric_catalog_b)
    assert len(recorded_prompts) == 1
    assert len(fleet_events) == 1
    assert fleet_events[0].metric_delta == pytest.approx(0.0)
    assert fleet_events[0].extra["combination"] == selected
    assert fleet_events[0].extra["prior_combination"] == expected_prior
    assert '"theta_extpa":' in recorded_prompts[0]

    # Also verify pure DataFrame column inference (no sweep metadata in manifests)
    # and heuristic fallback text output.
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    fallback_text, _, fallback_payload = compare_runs_module.compare_runs(
        current_summary=current_summary,
        current_manifest={"seed": 42},
        prior_summary=prior_summary,
        prior_manifest={"seed": 42},
        combination=selected,
        questions="Did risk change?",
    )
    assert fallback_payload.status == "fallback"
    assert fallback_payload.combination == selected
    assert fallback_payload.prior_combination == expected_prior
    assert f"Combination: current={selected}, prior={expected_prior}" in fallback_text
    assert "delta=+0.0000%" in fallback_text
    assert fleet_events[-1].metric_delta == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("current_theta", "prior_theta", "expected_match"),
    [
        pytest.param(2.0, 1.9999999999, False, id="different-effective-shares"),
        pytest.param(2.0, 0.02, True, id="equivalent-effective-shares"),
        pytest.param(100.0, 100.00000001, False, id="upper-boundary-different-effective-shares"),
        pytest.param(100.0, 1.0, True, id="upper-boundary-equivalent-effective-shares"),
    ],
)
def test_compare_runs_matches_real_sweeps_by_effective_share(
    monkeypatch: pytest.MonkeyPatch,
    current_theta: float,
    prior_theta: float,
    expected_match: bool,
) -> None:
    from contextlib import nullcontext
    from pathlib import Path

    import pa_core.llm.compare_runs as compare_runs_module
    from pa_core.config import ModelConfig, SweepConfig, SweepParameter
    from pa_core.data import load_index_returns
    from pa_core.reporting.sweep_excel import consolidate_sweep_summary
    from pa_core.sweep import SweepRunner

    index = load_index_returns(
        str(Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv")
    )

    def run_sweep(theta: float) -> tuple[pd.DataFrame, dict]:
        config = ModelConfig(
            N_SIMULATIONS=100,
            N_MONTHS=24,
            financing_mode="broadcast",
            external_pa_capital=400.0,
            internal_pa_capital=600.0,
            active_ext_capital=0.0,
            sweep=SweepConfig(parameters={"theta_extpa": SweepParameter(values=[theta])}),
        )
        summary = consolidate_sweep_summary(SweepRunner(config, index, seed=42).run())
        assert summary["theta_extpa"].eq(theta).all()
        return summary, {"seed": 42, "config": config.model_dump()}

    current_summary, current_manifest = run_sweep(current_theta)
    prior_summary, prior_manifest = run_sweep(prior_theta)
    current_te = build_metric_catalog(current_summary, combination="Run0")["monthly_TE"]
    prior_te = build_metric_catalog(prior_summary, combination="Run0")["monthly_TE"]
    assert (current_te == pytest.approx(prior_te)) is expected_match

    prompts: list[str] = []
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", lambda event: None)
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: prompts.append(prompt) or "Matched share comparison",
    )

    _, _, payload = compare_runs(
        current_summary=current_summary,
        current_manifest=current_manifest,
        prior_summary=prior_summary,
        prior_manifest=prior_manifest,
        combination="Run0",
        questions="Did tracking error change?",
    )
    if expected_match:
        assert payload.status == "success"
        assert payload.prior_combination == "Run0"
        assert payload.metric_catalog_a == pytest.approx(payload.metric_catalog_b)
        assert len(prompts) == 1
    else:
        assert payload.status == "withheld"
        assert payload.error_category == "missing_prior_combination"
        assert payload.withheld_reason and "matching parameter point" in payload.withheld_reason
        assert payload.metric_catalog_b == {}
        assert prompts == []


def test_compare_runs_matches_each_raw_share_point_in_self_comparison(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_runs_module
    from pa_core.config import ModelConfig, SweepConfig, SweepParameter
    from pa_core.data import load_index_returns
    from pa_core.reporting.sweep_excel import consolidate_sweep_summary
    from pa_core.sweep import SweepRunner

    index_path = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"
    config = ModelConfig(
        N_SIMULATIONS=100,
        N_MONTHS=24,
        financing_mode="broadcast",
        external_pa_capital=400.0,
        internal_pa_capital=600.0,
        active_ext_capital=0.0,
        sweep=SweepConfig(parameters={"theta_extpa": SweepParameter(values=[1.0, 100.0])}),
    )
    summary = consolidate_sweep_summary(
        SweepRunner(config, load_index_returns(str(index_path)), seed=42).run()
    )
    assert summary["theta_extpa"].drop_duplicates().tolist() == [1.0, 100.0]
    manifest = {"seed": 42, "config": config.model_dump()}
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", lambda event: None)
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(
        compare_runs_module, "_invoke_comparison_llm", lambda *args, **kwargs: "Matched sweep"
    )

    for combination in ("Run0", "Run1"):
        _, _, payload = compare_runs(
            current_summary=summary,
            current_manifest=manifest,
            prior_summary=summary,
            prior_manifest=manifest,
            combination=combination,
            questions="Did tracking error change?",
        )
        assert payload.status == "success"
        assert payload.prior_combination == combination
        assert payload.metric_catalog_a == pytest.approx(payload.metric_catalog_b)


@pytest.mark.parametrize(
    ("explicit_sweep", "current_override", "prior_override", "same_run"),
    [
        pytest.param(False, True, True, False, id="mode-axes"),
        pytest.param(False, True, False, False, id="current-mode-override"),
        pytest.param(False, False, True, False, id="prior-mode-override"),
        pytest.param(True, True, True, False, id="explicit-axes"),
        pytest.param(False, True, True, True, id="compare-override-run-to-itself"),
    ],
)
def test_compare_runs_uses_effective_cli_sweep_axes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit_sweep: bool,
    current_override: bool,
    prior_override: bool,
    same_run: bool,
) -> None:
    from contextlib import nullcontext

    import yaml

    import pa_core.llm.compare_runs as compare_runs_module
    from pa_core.cli import main

    config = {
        "N_SIMULATIONS": 10,
        "N_MONTHS": 12,
        "financing_mode": "broadcast",
        "external_pa_capital": 400.0,
        "internal_pa_capital": 500.0,
        "active_ext_capital": 100.0,
        "external_pa_alpha_max_pct": 25.0,
        "external_pa_alpha_step_pct": 25.0,
        "active_share_max_pct": 50.0,
        "active_share_step_pct": 25.0,
    }
    index_path = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"

    def run_cli_sweep(
        run_dir: Path,
        theta_values: list[float],
        active_shares: list[float],
        *,
        override_mode: bool,
    ) -> tuple[pd.DataFrame, dict]:
        run_dir.mkdir()
        run_config: dict[str, object] = dict(config)
        config_mode = "returns" if override_mode else "alpha_shares"
        run_config["analysis_mode"] = config_mode
        run_config["external_pa_alpha_min_pct"] = theta_values[0] * 100
        run_config["active_share_min_pct"] = active_shares[0] * 100
        if explicit_sweep:
            run_config["sweep"] = {"parameters": {"theta_extpa": {"values": theta_values}}}
        config_path = run_dir / "config.yaml"
        config_path.write_text(yaml.safe_dump(run_config))
        output_path = run_dir / "sweep.xlsx"
        mode_args = ["--mode", "alpha_shares"] if override_mode else []
        main(
            [
                "--config",
                str(config_path),
                "--index",
                str(index_path),
                "--output",
                str(output_path),
                *mode_args,
                "--seed",
                "42",
            ],
            emit_deprecation_warning=False,
        )
        manifest = json.loads((run_dir / "manifest.json").read_text())
        summary = pd.read_excel(output_path, sheet_name="Summary")
        assert manifest["config"]["analysis_mode"] == config_mode
        assert manifest["cli_args"]["mode"] == ("alpha_shares" if override_mode else None)
        assert summary["theta_extpa"].drop_duplicates().tolist() == theta_values
        if explicit_sweep:
            assert "active_share" not in summary.columns
        else:
            assert summary["active_share"].drop_duplicates().tolist() == active_shares
        assert {"mu_H", "sigma_H", "mu_E", "sigma_E"}.isdisjoint(summary.columns)
        return summary, manifest

    current_dir = tmp_path / "current"
    current_points = [0.0, 0.25] if same_run else [0.25]
    prior_active_shares = [0.25, 0.5]
    current_summary, current_manifest = run_cli_sweep(
        current_dir,
        current_points,
        prior_active_shares if same_run else [0.5],
        override_mode=current_override,
    )
    expected_prior = "Run1" if explicit_sweep else "Run3"
    if same_run:
        prior_dir = current_dir
        prior_summary, prior_manifest = current_summary, current_manifest
        current_combination = expected_prior
    else:
        prior_dir = tmp_path / "prior"
        prior_summary, prior_manifest = run_cli_sweep(
            prior_dir, [0.0, 0.25], prior_active_shares, override_mode=prior_override
        )
        expected_metrics = build_metric_catalog(prior_summary, combination=expected_prior)
        # Each of these points agrees on only one axis in the built-in grid.
        other_points = ("Run0",) if explicit_sweep else ("Run1", "Run2")
        for other_point in other_points:
            assert build_metric_catalog(prior_summary, combination=other_point) != pytest.approx(
                expected_metrics
            )
        current_combination = "Run0"

    monkeypatch.setattr(compare_runs_module, "record_fleet_event", lambda event: None)
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda *args, **kwargs: "Matched CLI sweep comparison",
    )
    _, _, payload = compare_runs(
        current_summary=current_summary,
        current_manifest=current_manifest,
        prior_manifest_path=prior_dir / "manifest.json",
        combination=current_combination,
        questions="Did tracking error change?",
    )
    assert payload.status == "success", payload.withheld_reason
    assert payload.combination == current_combination
    assert payload.prior_combination == expected_prior
    assert payload.metric_catalog_a == pytest.approx(payload.metric_catalog_b)

    # Results uses these labels to fingerprint each side of the cached comparison.
    assert compare_runs_module.resolve_comparison_combination_requests(
        current_summary,
        combination=current_combination,
        prior_summary=prior_summary,
        current_manifest=current_manifest,
        prior_manifest=prior_manifest,
    ) == (current_combination, expected_prior)


@pytest.mark.parametrize(
    ("manifest", "expected_axes"),
    [
        pytest.param(
            {"config": {"analysis_mode": "returns"}, "cli_args": {"mode": "alpha_shares"}},
            ("active_share", "theta_extpa"),
            id="cli-mode-overrides-config",
        ),
        pytest.param(
            {"config": {"Analysis mode": "alpha_shares"}, "cli_args": {"mode": None}},
            ("active_share", "theta_extpa"),
            id="yaml-alias-when-cli-mode-unset",
        ),
        pytest.param(
            {
                "config": {"analysis_mode": "returns"},
                "cli_args": {"mode": "single_with_sensitivity"},
            },
            (),
            id="non-sweep-cli-mode-does-not-fallback-to-config",
        ),
        pytest.param(
            {
                "config": {"analysis_mode": "returns"},
                "cli_args": {"mode": "alpha_shares", "sensitivity": True},
            },
            (),
            id="sensitivity-flag-disables-cli-mode-sweep-axes",
        ),
        pytest.param(
            {
                "config": {
                    "analysis_mode": "returns",
                    "sweep": {"parameters": {"theta_extpa": {"values": [0.2, 0.5]}}},
                },
                "cli_args": {"mode": "alpha_shares", "sensitivity": True},
            },
            (),
            id="sensitivity-flag-disables-explicit-sweep-axes",
        ),
        pytest.param(
            {
                "config": {
                    "analysis_mode": "single_with_sensitivity",
                    "sweep": {"parameters": {"theta_extpa": {"values": [0.2, 0.5]}}},
                },
                "cli_args": {"mode": None, "sensitivity": False},
            },
            (),
            id="cli-single-with-sensitivity-mode-disables-explicit-sweep-axes",
        ),
        pytest.param(
            {
                "config": {
                    "analysis_mode": "single_with_sensitivity",
                    "sweep": {"parameters": {"theta_extpa": {"values": [0.2, 0.5]}}},
                },
                "cli_args": {"mode": "alpha_shares", "sensitivity": False},
            },
            ("theta_extpa",),
            id="cli-sweep-mode-override-enables-explicit-sweep-axes",
        ),
    ],
)
def test_manifest_sweep_parameter_keys_handles_cli_override_and_alias(
    manifest: dict[str, object], expected_axes: tuple[str, ...]
) -> None:
    from pa_core.reporting.sweep_parameter_match import _manifest_sweep_parameter_keys

    assert _manifest_sweep_parameter_keys(manifest) == expected_axes


@pytest.mark.parametrize(
    ("current_theta", "first_prior_theta", "expected_prior"),
    [
        pytest.param(2.0, 0.02, "Run1", id="unique-exact-point"),
        pytest.param(2.0, 2.0, None, id="duplicate-exact-point"),
        pytest.param(2.0000000001, 0.02, None, id="normalized-tie"),
    ],
)
def test_compare_runs_resolves_equivalent_normalized_share_points(
    monkeypatch: pytest.MonkeyPatch,
    current_theta: float,
    first_prior_theta: float,
    expected_prior: str | None,
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_runs_module

    current_summary = _parameterized_sweep_summary(
        [("Run0", {"theta_extpa": current_theta}, 0.011, -0.030)]
    )
    prior_summary = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": first_prior_theta}, 0.011, -0.030),
            ("Run1", {"theta_extpa": 2.0}, 0.012, -0.031),
        ]
    )
    manifest = {
        "seed": 42,
        "config": {"sweep": {"parameters": {"theta_extpa": {"values": [0.02, 2.0]}}}},
    }
    prompts: list[str] = []
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", lambda event: None)
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: prompts.append(prompt) or "Matched share comparison",
    )

    _, _, payload = compare_runs(
        current_summary=current_summary,
        current_manifest=manifest,
        prior_summary=prior_summary,
        prior_manifest=manifest,
        combination="Run0",
        questions="Did tracking error change?",
    )

    assert compare_runs_module.resolve_comparison_combination_requests(
        current_summary,
        combination="Run0",
        prior_summary=prior_summary,
        current_manifest=manifest,
        prior_manifest=manifest,
    ) == ("Run0", expected_prior)
    if expected_prior is None:
        assert payload.status == "withheld"
        assert payload.error_category == "ambiguous_prior_combination"
        assert (
            payload.withheld_reason
            and "multiple Total rows matching parameter point" in payload.withheld_reason
        )
        assert prompts == []
    else:
        assert payload.status == "success"
        assert payload.prior_combination == expected_prior
        assert payload.metric_catalog_b["monthly_TE"] == pytest.approx(0.012)
        assert len(prompts) == 1


def _parameterized_sweep_summary(
    points: list[tuple[str, dict[str, object], float, float]],
    *,
    use_combination_id: bool = False,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for combo, params, te, cvar in points:
        combo_key = "combination_id" if use_combination_id else "Combination"
        combo_val: object = int(combo.removeprefix("Run")) if use_combination_id else combo
        rows.append(
            {
                "Agent": "Base",
                combo_key: combo_val,
                **params,
                "monthly_TE": 0.0,
                "monthly_CVaR": -0.02,
                "monthly_BreachProb": 0.0,
            }
        )
        rows.append(
            {
                "Agent": "Total",
                combo_key: combo_val,
                **params,
                "monthly_TE": te,
                "monthly_CVaR": cvar,
                "monthly_BreachProb": 0.05,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("cli_mode_override", [False, True], ids=["inferred-axes", "cli-mode"])
def test_compare_runs_sweep_parameter_point_missing_withholds_without_ordinal_fallback(
    monkeypatch: pytest.MonkeyPatch, cli_mode_override: bool
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_runs_module

    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5, "active_share": 0.5}, 0.012, -0.032),
            ("Run1", {"theta_extpa": 1.0, "active_share": 0.2}, 0.015, -0.035),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5, "active_share": 0.2}, 0.010, -0.030),
            ("Run1", {"theta_extpa": 1.0, "active_share": 0.2}, 0.015, -0.035),
        ]
    )
    manifest: dict[str, object] = {"seed": 42}
    if cli_mode_override:
        manifest.update(config={"analysis_mode": "returns"}, cli_args={"mode": "alpha_shares"})

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "Explicit override comparison",
    )

    # Both Run0 rows share theta_extpa, but only the current row has active_share=0.5.
    text, trace_url, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest=manifest,
        prior_summary=prior_df,
        prior_manifest=manifest,
        combination="Run0",
        questions="Did risk change?",
    )
    assert recorded_prompts == []
    assert trace_url is None
    assert text.startswith("Comparison withheld:")
    assert "matching parameter point" in text
    assert "active_share=0.5" in text
    assert "theta_extpa=0.5" in text
    guidance = text.split("Guidance:")[-1]
    assert "Run1" in guidance
    assert "Run0" not in guidance
    assert payload.status == "withheld"
    assert payload.error_category == "missing_prior_combination"
    assert payload.metric_catalog_a == {}
    assert payload.metric_catalog_b == {}
    assert fleet_events[-1].metric_delta is None

    # Explicit prior_combination override is still honored when requested directly.
    override_text, _, override_payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest=manifest,
        prior_summary=prior_df,
        prior_manifest=manifest,
        combination="Run0",
        prior_combination="Run0",
        questions="Compare different points explicitly?",
    )
    assert override_text == "Explicit override comparison"
    assert override_payload.status == "success"
    assert override_payload.combination == "Run0"
    assert override_payload.prior_combination == "Run0"
    assert override_payload.metric_catalog_a["monthly_TE"] == pytest.approx(0.012)
    assert override_payload.metric_catalog_b["monthly_TE"] == pytest.approx(0.010)


def test_compare_runs_sweep_parameter_point_duplicate_in_prior_withholds_as_ambiguous(
    monkeypatch,
) -> None:
    import pa_core.llm.compare_runs as compare_runs_module

    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5}, 0.012, -0.032),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5}, 0.012, -0.032),
            ("Run2", {"theta_extpa": 0.5}, 0.013, -0.033),
        ]
    )

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "SHOULD NOT RUN",
    )

    text, _, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest={"seed": 42},
        prior_summary=prior_df,
        prior_manifest={"seed": 42},
        combination="Run0",
        questions="Did risk change?",
    )
    assert recorded_prompts == []
    assert text.startswith("Comparison withheld:")
    assert "theta_extpa=0.5" in text
    assert payload.status == "withheld"
    assert payload.error_category == "ambiguous_prior_combination"
    assert fleet_events[-1].metric_delta is None


def test_compare_runs_sweep_mismatched_parameter_axes_withholds_without_ordinal_fallback(
    monkeypatch,
) -> None:
    import pa_core.llm.compare_runs as compare_runs_module

    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.0}, 0.010, -0.030),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"active_share": 0.2}, 0.011, -0.031),
            ("Run1", {"active_share": 0.8}, 0.016, -0.036),
        ]
    )

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "SHOULD NOT RUN",
    )

    text, _, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest={"seed": 42},
        prior_summary=prior_df,
        prior_manifest={"seed": 42},
        combination="Run0",
        questions="Did risk change?",
    )
    assert recorded_prompts == []
    assert text.startswith("Comparison withheld:")
    assert "theta_extpa" in text and "active_share" in text
    assert payload.status == "withheld"
    assert payload.error_category == "missing_prior_combination"
    assert fleet_events[-1].metric_delta is None


def test_compare_runs_multi_parameter_reordered_sweep_with_combination_id_and_float_tolerance(
    monkeypatch,
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_runs_module

    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.0, "active_share": 0.3}, 0.011, -0.031),
            ("Run1", {"theta_extpa": 1.0, "active_share": 0.7}, 0.018, -0.041),
        ],
        use_combination_id=True,
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 1.0, "active_share": 0.7}, 0.018, -0.041),
            ("Run1", {"theta_extpa": 0, "active_share": 0.30000000000000004}, 0.011, -0.031),
        ],
        use_combination_id=True,
    )

    req_cur, req_prior = compare_runs_module.resolve_comparison_combination_requests(
        current_df,
        combination=0,
        prior_summary=prior_df,
    )
    assert req_cur == 0
    assert req_prior == "Run1"

    fleet_events: list[object] = []
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: "Multi-param match",
    )

    text, _, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest={"seed": 42},
        prior_summary=prior_df,
        prior_manifest={"seed": 42},
        combination=0,
        questions="Did risk change?",
    )
    assert text == "Multi-param match"
    assert payload.status == "success"
    assert payload.combination == "Run0"
    assert payload.prior_combination == "Run1"
    assert payload.metric_catalog_a == pytest.approx(payload.metric_catalog_b)
    assert fleet_events[-1].metric_delta == pytest.approx(0.0)


def test_compare_runs_duplicate_index_rows_extract_selected_combination_parameters(
    monkeypatch,
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_runs_module

    run0_frame = _parameterized_sweep_summary([("Run0", {"theta_extpa": 0.0}, 0.011, -0.031)])
    run1_frame = _parameterized_sweep_summary([("Run1", {"theta_extpa": 1.0}, 0.019, -0.044)])
    # Concatenating without ignore_index=True gives Run0 and Run1 identical index labels.
    current_df = pd.concat([run0_frame, run1_frame], ignore_index=False)
    prior_df = pd.concat(
        [
            _parameterized_sweep_summary([("Run0", {"theta_extpa": 1.0}, 0.019, -0.044)]),
            _parameterized_sweep_summary([("Run1", {"theta_extpa": 0.0}, 0.011, -0.031)]),
        ],
        ignore_index=False,
    )

    fleet_events: list[object] = []
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: "Duplicate-index match",
    )

    text, _, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest={"seed": 42},
        prior_summary=prior_df,
        prior_manifest={"seed": 42},
        combination="Run1",
        questions="Did risk change?",
    )
    assert text == "Duplicate-index match"
    assert payload.status == "success"
    assert payload.combination == "Run1"
    assert payload.prior_combination == "Run0"
    assert payload.metric_catalog_a == pytest.approx(payload.metric_catalog_b)
    assert fleet_events[-1].metric_delta == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("current_cols", "expected_missing"),
    [
        ({"theta_extpa": 0.0}, ("active_share",)),
        ({}, ("active_share", "theta_extpa")),
    ],
)
@pytest.mark.parametrize("axis_source", ["explicit-config", "cli-override", "cli-only"])
def test_compare_runs_missing_declared_sweep_axis_withholds_comparison(
    monkeypatch: pytest.MonkeyPatch,
    current_cols: dict[str, float],
    expected_missing: tuple[str, ...],
    axis_source: str,
) -> None:
    import pa_core.llm.compare_runs as compare_runs_module

    current_df = _parameterized_sweep_summary(
        [
            ("Run0", current_cols, 0.010, -0.030),
            (
                "Run1",
                {k: v + 1.0 for k, v in current_cols.items()},
                0.015,
                -0.035,
            ),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.0}, 0.010, -0.030),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    current_manifest: dict[str, object] = {"seed": 42}
    if axis_source == "explicit-config":
        current_manifest["config"] = {
            "sweep": {
                "method": "grid",
                "parameters": {
                    "theta_extpa": {"values": [0.0, 1.0]},
                    "active_share": {"values": [0.2, 0.8]},
                },
            }
        }
    else:
        current_manifest["cli_args"] = {"mode": "alpha_shares"}
        if axis_source == "cli-override":
            current_manifest["config"] = {"analysis_mode": "returns"}
    prior_manifest = {
        "seed": 42,
        "config": {
            "sweep": {
                "method": "grid",
                "parameters": {
                    "theta_extpa": {"values": [0.0, 1.0]},
                },
            }
        },
    }

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "SHOULD NOT RUN",
    )

    req_cur, req_prior = compare_runs_module.resolve_comparison_combination_requests(
        current_df,
        combination="Run0",
        prior_summary=prior_df,
        current_manifest=current_manifest,
        prior_manifest=prior_manifest,
    )
    assert req_cur == "Run0"
    assert req_prior is None

    text, _, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest=current_manifest,
        prior_summary=prior_df,
        prior_manifest=prior_manifest,
        combination="Run0",
        questions="Did risk change?",
    )
    assert recorded_prompts == []
    assert text.startswith("Comparison withheld:")
    missing_columns = ", ".join(expected_missing)
    expected_reason = (
        f"current summary is missing declared sweep parameter column(s) ({missing_columns})"
    )
    assert expected_reason in text
    assert payload.withheld_reason is not None and expected_reason in payload.withheld_reason
    assert payload.status == "withheld"
    assert payload.error_category == "missing_prior_combination"
    assert fleet_events[-1].metric_delta is None


@pytest.mark.parametrize("missing_value", [None, float("nan")])
@pytest.mark.parametrize("missing_side", ["current", "prior", "both"])
def test_compare_runs_missing_parameter_values_withhold_automatic_matching(
    monkeypatch, missing_value: object, missing_side: str
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_runs_module

    cur_val = missing_value if missing_side in {"current", "both"} else 0.0
    prior_val = missing_value if missing_side in {"prior", "both"} else 0.0

    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": cur_val}, 0.011, -0.031),
            ("Run1", {"theta_extpa": 1.0}, 0.018, -0.041),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": prior_val}, 0.012, -0.032),
            ("Run1", {"theta_extpa": 1.0}, 0.018, -0.041),
        ]
    )
    manifest = {
        "seed": 42,
        "config": {
            "sweep": {
                "method": "grid",
                "parameters": {"theta_extpa": {"values": [0.0, 1.0]}},
            }
        },
    }

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []
    monkeypatch.setattr(
        compare_runs_module, "langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "Explicit override ok",
    )

    text, _, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest=manifest,
        prior_summary=prior_df,
        prior_manifest=manifest,
        combination="Run0",
        questions="Did risk change?",
    )
    assert recorded_prompts == []
    assert text.startswith("Comparison withheld:")
    assert "theta_extpa" in text
    assert payload.status == "withheld"
    assert payload.error_category == "missing_prior_combination"
    assert fleet_events[-1].metric_delta is None

    # Explicit prior_combination override bypasses automatic parameter matching.
    override_text, _, override_payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest=manifest,
        prior_summary=prior_df,
        prior_manifest=manifest,
        combination="Run0",
        prior_combination="Run0",
        questions="Did risk change?",
    )
    assert override_text == "Explicit override ok"
    assert override_payload.status == "success"
    assert override_payload.combination == "Run0"
    assert override_payload.prior_combination == "Run0"
    assert len(recorded_prompts) == 1


@pytest.mark.parametrize(
    ("scenario", "current_df", "prior_df", "combination", "expected_category"),
    [
        (
            "ambiguous_both",
            _two_combination_sweep_summary(reverse=False),
            _two_combination_sweep_summary(reverse=True),
            None,
            "ambiguous_combination",
        ),
        (
            "missing_prior_combination",
            _two_combination_sweep_summary(reverse=False),
            _two_combination_sweep_summary(reverse=False).assign(
                Combination=lambda df: df["Combination"].replace({"Run0": "Run2", "Run1": "Run3"})
            ),
            "Run1",
            "missing_prior_combination",
        ),
        (
            "ambiguous_prior_single_current",
            pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.02]}),
            _two_combination_sweep_summary(reverse=False),
            None,
            "ambiguous_prior_combination",
        ),
        (
            "missing_prior_combination_on_unlabelled_prior",
            _two_combination_sweep_summary(reverse=False),
            pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.02]}),
            "Run1",
            "missing_prior_combination",
        ),
    ],
)
def test_compare_runs_withholds_missing_or_ambiguous_selection(
    monkeypatch, scenario, current_df, prior_df, combination, expected_category
):
    import pa_core.llm.compare_runs as compare_runs_module

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []

    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "SHOULD NOT RUN",
    )

    text, trace_url, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest={"seed": 42},
        prior_summary=prior_df,
        prior_manifest={"seed": 42},
        combination=combination,
        questions="What changed?",
    )

    assert recorded_prompts == [], f"{scenario}: withheld comparison must not invoke LLM"
    assert trace_url is None
    assert text.startswith("Comparison withheld:")
    assert "Guidance:" in text
    assert "delta=" not in text
    assert payload.status == "withheld"
    assert payload.error_category == expected_category
    assert payload.withheld_reason
    assert payload.metric_catalog_a == {}
    assert payload.metric_catalog_b == {}
    assert payload.prompt == ""
    assert len(fleet_events) == 1
    assert fleet_events[0].metric_delta is None
    assert fleet_events[0].validation_status == "withheld"
    assert fleet_events[0].error_category == expected_category
    assert fleet_events[0].prompt_hash is None


def _lone_prior_run2_summary() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Agent": ["Total"],
            "Combination": ["Run2"],
            "monthly_TE": [0.01],
            "monthly_CVaR": [-0.02],
        }
    )


@pytest.mark.parametrize("blank_prior", [" ", ""])
def test_compare_runs_blank_prior_combination_withholds_like_omitted(
    monkeypatch, blank_prior: str
) -> None:
    import pa_core.llm.compare_runs as compare_runs_module

    recorded_prompts: list[str] = []
    fleet_events: list[object] = []
    monkeypatch.setattr(compare_runs_module, "record_fleet_event", fleet_events.append)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: recorded_prompts.append(prompt) or "SHOULD NOT RUN",
    )

    current_df = _two_combination_sweep_summary(reverse=False)
    prior_df = _lone_prior_run2_summary()
    kwargs = {
        "current_summary": current_df,
        "current_manifest": {"seed": 42},
        "prior_summary": prior_df,
        "prior_manifest": {"seed": 42},
        "combination": "Run1",
        "questions": "What changed?",
    }
    omitted_text, _, omitted_payload = compare_runs_module.compare_runs(
        **kwargs,
        prior_combination=None,
    )
    assert recorded_prompts == []
    blank_text, _, blank_payload = compare_runs_module.compare_runs(
        **kwargs,
        prior_combination=blank_prior,
    )
    assert recorded_prompts == []

    for text, payload in ((omitted_text, omitted_payload), (blank_text, blank_payload)):
        assert text.startswith("Comparison withheld:")
        assert "delta=" not in text
        assert payload.status == "withheld"
        assert payload.error_category == "missing_prior_combination"
        assert payload.metric_catalog_a == {}
        assert payload.metric_catalog_b == {}
        assert payload.prompt == ""

    assert len(fleet_events) == 2
    for event in fleet_events:
        assert event.metric_delta is None
        assert event.validation_status == "withheld"
        assert event.prompt_hash is None


def test_compare_runs_withheld_guidance_suggests_only_uniquely_resolvable_shared_labels(
    monkeypatch,
) -> None:
    import pa_core.llm.compare_runs as compare_runs_module

    monkeypatch.setattr(compare_runs_module, "record_fleet_event", lambda *a, **k: None)
    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda *a, **k: "SHOULD NOT RUN",
    )

    current_df = pd.DataFrame(
        [
            {"Agent": "Total", "Combination": "Run1", "monthly_TE": 0.01, "monthly_CVaR": -0.02},
            {"Agent": "Total", "Combination": "Run1", "monthly_TE": 0.02, "monthly_CVaR": -0.03},
            {"Agent": "Total", "Combination": "Run0", "monthly_TE": 0.03, "monthly_CVaR": -0.04},
        ]
    )
    prior_df = _two_combination_sweep_summary(reverse=False)

    text, _, payload = compare_runs_module.compare_runs(
        current_summary=current_df,
        current_manifest={"seed": 42},
        prior_summary=prior_df,
        prior_manifest={"seed": 42},
        questions="What changed?",
    )

    assert payload.status == "withheld"
    assert "Run0" in text
    assert "Run1" not in text.split("Guidance:")[-1]


def test_compare_runs_returns_text_trace_and_payload(monkeypatch, tmp_path):
    current_summary = pd.DataFrame(
        {"Agent": ["Base", "Total"], "monthly_TE": [0.05, 0.03], "monthly_CVaR": [-0.08, -0.05]}
    )
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame(
        {"Agent": ["Base", "Total"], "monthly_TE": [0.02, 0.01], "monthly_CVaR": [-0.06, -0.04]}
    ).to_excel(prior_output, sheet_name="Summary", index=False)
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    from contextlib import nullcontext

    monkeypatch.setattr(
        "pa_core.llm.compare_runs.langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs._invoke_comparison_llm",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline fallback")),
    )

    text, trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_manifest_path), "seed": 2},
        questions="What changed?",
        provider_name="openai",
        model_name="gpt-4o-mini",
    )

    assert isinstance(text, str)
    assert "comparison" in text.lower() or len(text) > 0
    assert trace_url is None
    assert payload.status == "fallback"
    assert payload.config_diff
    assert payload.prior_manifest_path == str(prior_manifest_path)
    assert "monthly_TE: prior=1.0000%, current=3.0000%, delta=+2.0000%" in text
    assert "monthly_CVaR: prior=-4.0000%, current=-5.0000%, delta=-1.0000%" in text


def test_compare_runs_uses_explicit_prior_manifest_path_without_previous_run(
    monkeypatch, tmp_path
) -> None:
    from contextlib import nullcontext

    run_dir = tmp_path / "selected_prior"
    run_dir.mkdir()
    prior_output = run_dir / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.05], "monthly_CVaR": [-0.06]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = run_dir / "manifest.json"
    prior_manifest = {
        "cli_args": {"output": "prior.xlsx"},
        "artifact_paths": {"output": "prior.xlsx"},
        "seed": 99,
    }
    prior_manifest_path.write_text(json.dumps(prior_manifest))
    prior_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.05], "monthly_CVaR": [-0.06]}
    )
    current_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
    )

    monkeypatch.setattr(
        "pa_core.llm.compare_runs.langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs._invoke_comparison_llm",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline fallback")),
    )

    _text, _trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"seed": 2},
        questions="What changed?",
        prior_summary=prior_summary,
        prior_manifest=prior_manifest,
        prior_manifest_path=prior_manifest_path,
    )

    assert payload.prior_manifest_path == str(prior_manifest_path)
    assert payload.prior_summary_path == str(prior_output)
    assert payload.metric_catalog_b["monthly_TE"] == pytest.approx(0.05)


def test_compare_runs_loads_explicit_prior_manifest_path_without_prior_manifest_mapping(
    monkeypatch, tmp_path
) -> None:
    from contextlib import nullcontext

    runs_root = tmp_path / "runs"
    prior_a_dir = runs_root / "prior_a"
    prior_b_dir = runs_root / "prior_b"
    for directory in (prior_a_dir, prior_b_dir):
        directory.mkdir(parents=True)

    prior_a_output = prior_a_dir / "prior_a.xlsx"
    prior_b_output = prior_b_dir / "prior_b.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]}).to_excel(
        prior_a_output, sheet_name="Summary", index=False
    )
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.05]}).to_excel(
        prior_b_output, sheet_name="Summary", index=False
    )
    prior_a_manifest_path = prior_a_dir / "manifest.json"
    prior_b_manifest_path = prior_b_dir / "manifest.json"
    prior_b_manifest = {
        "cli_args": {"output": "prior_b.xlsx"},
        "artifact_paths": {"output": "prior_b.xlsx"},
        "seed": 2,
    }
    prior_a_manifest_path.write_text(
        json.dumps(
            {
                "cli_args": {"output": "prior_a.xlsx"},
                "artifact_paths": {"output": "prior_a.xlsx"},
                "seed": 1,
            }
        )
    )
    prior_b_manifest_path.write_text(json.dumps(prior_b_manifest))
    prior_b_summary = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.05]})
    current_summary = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.03]})

    monkeypatch.setattr(
        "pa_core.llm.compare_runs.langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs._invoke_comparison_llm",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline fallback")),
    )

    _text, _trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_a_manifest_path), "seed": 3},
        questions="What changed?",
        prior_summary=prior_b_summary,
        prior_manifest_path=prior_b_manifest_path,
    )

    assert payload.prior_manifest_path == str(prior_b_manifest_path)
    assert payload.prior_summary_path == str(prior_b_output)
    assert payload.metric_catalog_b["monthly_TE"] == pytest.approx(0.05)


def test_compare_runs_prefers_selected_prior_manifest_path_over_previous_run(
    monkeypatch, tmp_path
) -> None:
    from contextlib import nullcontext

    runs_root = tmp_path / "runs"
    prior_a_dir = runs_root / "prior_a"
    prior_b_dir = runs_root / "prior_b"
    for directory in (prior_a_dir, prior_b_dir):
        directory.mkdir(parents=True)

    prior_a_output = prior_a_dir / "prior_a.xlsx"
    prior_b_output = prior_b_dir / "prior_b.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]}).to_excel(
        prior_a_output, sheet_name="Summary", index=False
    )
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.05]}).to_excel(
        prior_b_output, sheet_name="Summary", index=False
    )
    prior_a_manifest_path = prior_a_dir / "manifest.json"
    prior_b_manifest_path = prior_b_dir / "manifest.json"
    prior_a_manifest = {
        "cli_args": {"output": "prior_a.xlsx"},
        "artifact_paths": {"output": "prior_a.xlsx"},
        "seed": 1,
    }
    prior_b_manifest = {
        "cli_args": {"output": "prior_b.xlsx"},
        "artifact_paths": {"output": "prior_b.xlsx"},
        "seed": 2,
    }
    prior_a_manifest_path.write_text(json.dumps(prior_a_manifest))
    prior_b_manifest_path.write_text(json.dumps(prior_b_manifest))
    prior_b_summary = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.05]})
    current_summary = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.03]})

    events: list[object] = []
    monkeypatch.setattr(
        "pa_core.llm.compare_runs.langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr("pa_core.llm.compare_runs.record_fleet_event", events.append)
    monkeypatch.setattr(
        "pa_core.llm.compare_runs._invoke_comparison_llm",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline fallback")),
    )

    _text, _trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_a_manifest_path), "seed": 3},
        questions="What changed?",
        prior_summary=prior_b_summary,
        prior_manifest=prior_b_manifest,
        prior_manifest_path=prior_b_manifest_path,
    )

    assert payload.prior_manifest_path == str(prior_b_manifest_path)
    assert payload.prior_summary_path == str(prior_b_output)
    assert payload.metric_catalog_b["monthly_TE"] == pytest.approx(0.05)
    assert events
    assert events[0].artifact_ref == str(prior_b_output)
    assert events[0].extra["prior_manifest_path"] == str(prior_b_manifest_path)


def test_compare_runs_withheld_reports_selected_prior_manifest_path(monkeypatch, tmp_path) -> None:
    import pa_core.llm.compare_runs as compare_runs_module

    prior_a_dir = tmp_path / "prior_a"
    prior_b_dir = tmp_path / "prior_b"
    for directory in (prior_a_dir, prior_b_dir):
        directory.mkdir()
    prior_b_output = prior_b_dir / "prior_b.xlsx"
    pd.DataFrame(
        [
            {"Agent": "Total", "Combination": "Run0", "monthly_TE": 0.02, "monthly_CVaR": -0.03},
            {"Agent": "Total", "Combination": "Run1", "monthly_TE": 0.05, "monthly_CVaR": -0.06},
        ]
    ).to_excel(prior_b_output, sheet_name="Summary", index=False)
    prior_a_manifest_path = prior_a_dir / "manifest.json"
    prior_b_manifest_path = prior_b_dir / "manifest.json"
    prior_b_manifest = {
        "cli_args": {"output": "prior_b.xlsx"},
        "artifact_paths": {"output": "prior_b.xlsx"},
        "seed": 2,
    }
    prior_a_manifest_path.write_text(json.dumps({"seed": 1}))
    prior_b_manifest_path.write_text(json.dumps(prior_b_manifest))
    prior_b_summary = pd.read_excel(prior_b_output, sheet_name="Summary")
    current_summary = pd.DataFrame(
        [
            {"Agent": "Total", "Combination": "Run1", "monthly_TE": 0.01, "monthly_CVaR": -0.02},
            {"Agent": "Total", "Combination": "Run1", "monthly_TE": 0.02, "monthly_CVaR": -0.03},
            {"Agent": "Total", "Combination": "Run0", "monthly_TE": 0.03, "monthly_CVaR": -0.04},
        ]
    )

    monkeypatch.setattr(
        compare_runs_module,
        "_invoke_comparison_llm",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("withheld must not invoke LLM")),
    )

    _text, _trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_a_manifest_path), "seed": 3},
        questions="What changed?",
        prior_summary=prior_b_summary,
        prior_manifest=prior_b_manifest,
        prior_manifest_path=prior_b_manifest_path,
    )

    assert payload.status == "withheld"
    assert payload.prior_manifest_path == str(prior_b_manifest_path)
    assert payload.prior_summary_path == str(prior_b_output)


@pytest.mark.parametrize("trace_failure", [None, "enter", "exit"])
def test_compare_runs_prefers_llm_text_when_available(
    monkeypatch, tmp_path, fake_langsmith_run, trace_failure
):
    fake_langsmith_run.fail_on = trace_failure
    current_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
    )
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    events = []
    monkeypatch.setattr("pa_core.llm.compare_runs.record_fleet_event", events.append)

    def invoke(*args, **kwargs):
        expected = None if trace_failure == "enter" else fake_langsmith_run.run
        assert fake_langsmith_run.active is expected
        return "LLM generated run comparison explanation."

    monkeypatch.setattr("pa_core.llm.compare_runs._invoke_comparison_llm", invoke)

    text, trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_manifest_path), "seed": 2},
        questions="What changed?",
        provider_name="openai",
        model_name="gpt-4o-mini",
        api_key="test-openai-key",
    )

    assert text == "LLM generated run comparison explanation."
    assert trace_url == (None if trace_failure == "enter" else fake_langsmith_run.run.url)
    assert events[0].trace_id == (None if trace_failure == "enter" else fake_langsmith_run.run.id)
    assert events[0].trace_url == trace_url
    assert fake_langsmith_run.calls[0]["name"] == "portable-alpha-run-comparison"
    assert fake_langsmith_run.active is None
    assert payload.prior_manifest_path == str(prior_manifest_path)


def test_compare_runs_uses_passed_prior_snapshot_instead_of_disk_reload(
    monkeypatch, tmp_path
) -> None:
    from contextlib import nullcontext

    current_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
    )
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest = {"cli_args": {"output": str(prior_output)}, "seed": 1}
    prior_manifest_path.write_text(json.dumps(prior_manifest))

    monkeypatch.setattr(
        "pa_core.llm.compare_runs.langsmith_tracing_context", lambda **kwargs: nullcontext()
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs._invoke_comparison_llm",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline fallback")),
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs.load_prior_summary",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("compare_runs must not reload prior summary when snapshot is passed")
        ),
    )

    swapped_prior = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.88], "monthly_CVaR": [-0.11]}
    )
    prior_output.unlink(missing_ok=True)
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )

    _, _, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_manifest_path), "seed": 2},
        questions="What changed?",
        prior_summary=swapped_prior,
        prior_manifest=prior_manifest,
    )

    assert payload.metric_catalog_b["monthly_TE"] == pytest.approx(0.88)


def test_compare_runs_passes_resolved_llm_config_to_invoke(monkeypatch, tmp_path) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_module

    current_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
    )
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    sentinel = LLMProviderConfig(
        provider_name="openai",
        credentials={"api_key": "resolved-once"},
        model_name="gpt-4o-mini",
    )
    resolve_calls: list[int] = []
    real_resolve = compare_module._resolve_comparison_llm_config

    def counting_resolve(**kwargs):
        resolve_calls.append(1)
        return real_resolve(**kwargs)

    invoke_kwargs: dict[str, object] = {}

    def capture_invoke(_prompt: str, **kwargs):
        invoke_kwargs.update(kwargs)
        return "llm narrative"

    monkeypatch.setattr(compare_module, "_resolve_comparison_llm_config", counting_resolve)
    monkeypatch.setattr(compare_module, "_invoke_comparison_llm", capture_invoke)
    monkeypatch.setattr(compare_module, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(compare_module, "record_fleet_event", lambda *args, **kwargs: None)
    monkeypatch.setenv("OPENAI_API_KEY", "resolved-once")

    text, _trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_manifest_path), "seed": 2},
        questions="What changed?",
        provider_name="openai",
        model_name="gpt-4o-mini",
    )

    assert text == "llm narrative"
    assert payload.status == "success"
    assert resolve_calls == [1]
    assert invoke_kwargs.get("llm_config_already_resolved") is True
    passed_config = invoke_kwargs.get("provider_config")
    assert isinstance(passed_config, LLMProviderConfig)
    assert passed_config.provider_name == sentinel.provider_name
    assert passed_config.model_name == sentinel.model_name
    assert passed_config.credentials.get("api_key") == sentinel.credentials["api_key"]


def test_invoke_comparison_llm_already_resolved_none_skips_env_reread(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key-must-not-be-used")
    with pytest.raises(ValueError, match="api_key"):
        _invoke_comparison_llm(
            "prompt",
            provider_config=None,
            provider_name="openai",
            model_name=None,
            api_key=None,
            llm_config_already_resolved=True,
        )


def test_compare_runs_threads_provider_config_to_llm(monkeypatch, tmp_path) -> None:
    current_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
    )
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    captured: dict[str, LLMProviderConfig] = {}

    def fake_create_llm(config: LLMProviderConfig):
        captured["config"] = config
        return object()

    _install_fake_chat_prompt(monkeypatch)
    monkeypatch.setattr("pa_core.llm.provider.create_llm", fake_create_llm)

    provider_config = LLMProviderConfig(
        provider_name="anthropic",
        credentials={"api_key": "sk-ant-test"},
        model_name="claude-test",
    )

    text, _, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_manifest_path), "seed": 2},
        questions="What changed?",
        provider_name="openai",
        provider_config=provider_config,
    )

    assert text == "provider response"
    assert captured["config"] == provider_config
    assert payload.prior_manifest_path == str(prior_manifest_path)


def _install_fake_chat_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeResponse:
        content = "provider response"

    class _FakeChain:
        def invoke(self, payload):
            assert "prompt" in payload
            return _FakeResponse()

    class _FakePrompt:
        def __or__(self, llm):
            return _FakeChain()

    class _FakeChatPromptTemplate:
        @staticmethod
        def from_messages(messages):
            assert messages == [("human", "{prompt}")]
            return _FakePrompt()

    fake_prompts = types.ModuleType("langchain_core.prompts")
    fake_prompts.ChatPromptTemplate = _FakeChatPromptTemplate
    fake_langchain_core = types.ModuleType("langchain_core")
    fake_langchain_core.prompts = fake_prompts
    monkeypatch.setitem(sys.modules, "langchain_core", fake_langchain_core)
    monkeypatch.setitem(sys.modules, "langchain_core.prompts", fake_prompts)


def test_invoke_comparison_llm_threads_anthropic_provider_config(monkeypatch) -> None:
    captured: dict[str, LLMProviderConfig] = {}

    def fake_create_llm(config: LLMProviderConfig):
        captured["config"] = config
        return object()

    _install_fake_chat_prompt(monkeypatch)
    monkeypatch.setattr("pa_core.llm.provider.create_llm", fake_create_llm)

    text = _invoke_comparison_llm(
        "Compare the runs.",
        provider_name="anthropic",
        model_name="claude-test",
        api_key="sk-ant-test",
    )

    assert text == "provider response"
    assert captured["config"].provider_name == "anthropic"
    assert captured["config"].model_name == "claude-test"
    assert captured["config"].credentials["api_key"] == "sk-ant-test"


def test_compare_runs_with_anthropic_provider_name_and_no_prebuilt_config(
    monkeypatch, tmp_path
) -> None:
    """End-to-end through ``compare_runs`` with ``provider_name="anthropic"`` and
    no pre-built ``provider_config`` — i.e. the path a dashboard user takes when
    they pick "anthropic" from the provider dropdown rather than supplying a
    prepared LLMProviderConfig.

    Follow-up to #1786 / PR #1787. The existing test
    ``test_compare_runs_threads_provider_config_to_llm`` exercises the
    short-circuit where a caller hands compare_runs a pre-built provider_config
    (provider_name="openai" but provider_config=<anthropic>); that proves the
    config-pass-through path but does NOT exercise the
    provider_name="anthropic" + provider_credentials code path the dashboard
    actually uses. The existing
    ``test_invoke_comparison_llm_threads_anthropic_provider_config`` exercises
    the lower-level helper directly, again bypassing compare_runs.

    This test closes the gap: ``compare_runs`` is called with
    ``provider_name="anthropic"`` (no pre-built provider_config) and asserts
    the LLMProviderConfig actually constructed and passed to ``create_llm``
    has provider_name=="anthropic", the model_name we requested, and the
    api_key+credentials we provided.
    """
    current_summary = pd.DataFrame(
        {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
    )
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    captured: dict[str, LLMProviderConfig] = {}

    def fake_create_llm(config: LLMProviderConfig):
        captured["config"] = config
        return object()

    _install_fake_chat_prompt(monkeypatch)
    monkeypatch.setattr("pa_core.llm.provider.create_llm", fake_create_llm)
    # The default-key fallback reads CLAUDE_API_STRANSKE for anthropic; clear
    # it so this test exercises ONLY the explicitly-passed api_key path and
    # doesn't depend on the host environment.
    monkeypatch.delenv("CLAUDE_API_STRANSKE", raising=False)

    text, _trace_url, payload = compare_runs(
        current_summary=current_summary,
        current_manifest={"previous_run": str(prior_manifest_path), "seed": 2},
        questions="What changed?",
        provider_name="anthropic",
        model_name="claude-sonnet-4-6",
        api_key="sk-ant-test",
        provider_credentials={"anthropic_version": "2026-01-01"},
    )

    assert text == "provider response"
    assert payload.prior_manifest_path == str(prior_manifest_path)

    # The end-to-end path constructed a fresh LLMProviderConfig from the
    # provider_name + model_name + api_key inputs (not from a pre-supplied
    # provider_config). This is the regression the test exists to guard
    # against: if a future refactor accidentally requires provider_config to
    # be pre-built, dashboard flows would silently fall through to the
    # heuristic-text path.
    cfg = captured["config"]
    assert cfg.provider_name == "anthropic"
    assert cfg.model_name == "claude-sonnet-4-6"
    assert cfg.credentials["api_key"] == "sk-ant-test"
    # Extra credentials (e.g. anthropic_version) thread through too.
    assert cfg.credentials["anthropic_version"] == "2026-01-01"


def test_invoke_comparison_llm_threads_azure_provider_credentials(monkeypatch) -> None:
    captured: dict[str, LLMProviderConfig] = {}

    def fake_create_llm(config: LLMProviderConfig):
        captured["config"] = config
        return object()

    _install_fake_chat_prompt(monkeypatch)
    monkeypatch.setattr("pa_core.llm.provider.create_llm", fake_create_llm)

    text = _invoke_comparison_llm(
        "Compare the runs.",
        provider_name="azure_openai",
        model_name="gpt-4o-mini",
        api_key="sk-azure-test",
        provider_credentials={
            "azure_endpoint": "https://example.openai.azure.com",
            "api_version": "2025-01-01-preview",
        },
    )

    assert text == "provider response"
    assert captured["config"].provider_name == "azure_openai"
    assert captured["config"].credentials["api_key"] == "sk-azure-test"
    assert captured["config"].credentials["azure_endpoint"] == "https://example.openai.azure.com"
    assert captured["config"].credentials["api_version"] == "2025-01-01-preview"


@pytest.mark.parametrize(
    "credential_source", ["explicit", "credentials", "config", "environment", "bearer"]
)
def test_comparison_fallback_redacts_credentials_and_chained_errors(
    monkeypatch, caplog, credential_source
):
    import importlib
    from contextlib import nullcontext

    module = importlib.import_module("pa_core.llm.compare_runs")
    marker = "synthetic-secret-2363"
    bearer = "header+secret/2363~=="
    options = {"provider_name": "openai"}
    if credential_source == "explicit":
        options["api_key"] = marker
    elif credential_source == "credentials":
        options["provider_credentials"] = {"api_key": marker}
    elif credential_source == "config":
        options["provider_config"] = LLMProviderConfig(
            provider_name="openai", credentials={"api_key": marker}, model_name=None
        )
    elif credential_source == "environment":
        monkeypatch.setenv("OPENAI_API_KEY", marker)
    else:
        marker = bearer
    monkeypatch.setattr(module, "load_prior_manifest", lambda _: ({}, None))
    monkeypatch.setattr(
        module,
        "load_prior_summary",
        lambda *a, **k: (pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01]}), None),
    )
    monkeypatch.setattr(module, "langsmith_tracing_context", lambda **k: nullcontext())
    monkeypatch.setattr(module, "record_fleet_event", lambda *a, **k: None)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    def fail(*args, **kwargs):
        try:
            raise ValueError("cause contains synthetic-cause-secret-2363")
        except ValueError as cause:
            message = f"provider rejected {marker}; Bearer {bearer}"
            if credential_source == "bearer":
                message = f"provider rejected Bearer {bearer}"
            raise RuntimeError(message) from cause

    monkeypatch.setattr(module, "_invoke_comparison_llm", fail)
    with caplog.at_level("WARNING", logger=module.__name__):
        text, trace, payload = module.compare_runs(
            current_summary=pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]}),
            current_manifest={},
            questions="What changed?",
            **options,
        )
    assert payload.status == "fallback"
    assert payload.error_category == "RuntimeError"
    assert trace is None
    assert text.startswith("Run-to-run comparison summary:")
    assert marker not in caplog.text and bearer not in caplog.text
    assert "synthetic-cause-secret-2363" not in caplog.text
    assert "[REDACTED]" in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_compare_runs_message_level_extracts_answer_from_structured_provider_reply(
    monkeypatch, tmp_path, socket_connect_guard
) -> None:
    pytest.importorskip("langchain_core")
    from contextlib import nullcontext

    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    from pa_core.llm import provider as llm_provider

    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    expected_answer = "First answer block. Second answer block."
    structured_reply = AIMessage(
        content=[
            {"type": "thinking", "thinking": "Internal reasoning must not appear."},
            {"type": "text", "text": "First answer block. "},
            {"type": "text", "text": "Second answer block."},
        ]
    )

    monkeypatch.setattr(
        llm_provider,
        "create_llm",
        lambda _config: RunnableLambda(lambda _: structured_reply),
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs.langsmith_tracing_context",
        lambda **kwargs: nullcontext(),
    )
    monkeypatch.setattr("pa_core.llm.compare_runs.record_fleet_event", lambda *a, **k: None)

    text, trace_url, payload = compare_runs(
        current_summary=pd.DataFrame(
            {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
        ),
        current_manifest={"previous_run": str(prior_manifest_path), "seed": 2},
        questions="What changed?",
        provider_config=LLMProviderConfig("openai", {"api_key": "sk-synthetic"}),
    )

    assert text == expected_answer
    assert payload.status == "success"
    assert trace_url is None
    assert "Internal reasoning" not in text
    assert socket_connect_guard[0] == []


def test_compare_runs_thinking_only_structured_reply_uses_heuristic_fallback(
    monkeypatch,
    tmp_path,
) -> None:
    pytest.importorskip("langchain_core")
    from contextlib import nullcontext

    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    from pa_core.llm import provider as llm_provider

    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest_path = tmp_path / "prior_manifest.json"
    prior_manifest_path.write_text(
        json.dumps({"cli_args": {"output": str(prior_output)}, "seed": 1})
    )

    monkeypatch.setattr(
        llm_provider,
        "create_llm",
        lambda _config: RunnableLambda(
            lambda _: AIMessage(
                content=[{"type": "thinking", "thinking": "Reasoning without answer text."}]
            )
        ),
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs.langsmith_tracing_context",
        lambda **kwargs: nullcontext(),
    )
    monkeypatch.setattr("pa_core.llm.compare_runs.record_fleet_event", lambda *a, **k: None)

    text, _, payload = compare_runs(
        current_summary=pd.DataFrame(
            {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
        ),
        current_manifest={"previous_run": str(prior_manifest_path), "seed": 2},
        questions="What changed?",
        provider_config=LLMProviderConfig("openai", {"api_key": "sk-synthetic"}),
    )

    assert payload.status == "fallback"
    assert payload.error_category == "empty_llm_response"
    assert text.startswith("Run-to-run comparison summary:")


def _question_comparison_input(tmp_path, prior_theta=0.2, current_theta=0.8):
    prior_output = tmp_path / "question-prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest = tmp_path / "question-prior.json"
    prior_manifest.write_text(
        json.dumps(
            {
                "cli_args": {"output": str(prior_output)},
                "seed": 1,
                "config": {"theta_extpa": prior_theta},
            }
        )
    )
    return {
        "previous_run": str(prior_manifest),
        "seed": 2,
        "config": {"theta_extpa": current_theta},
    }


@pytest.mark.parametrize("question", ["Why did tracking error rise?", "", " \t\n"])
def test_comparison_question_reaches_provider_prompt(monkeypatch, tmp_path, question):
    import importlib
    from contextlib import nullcontext

    from pa_core.llm.compare_runs import DEFAULT_COMPARISON_QUESTIONS

    module = importlib.import_module("pa_core.llm.compare_runs")
    captured = []
    monkeypatch.setattr(
        module,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: captured.append(prompt) or "Provider comparison",
    )
    monkeypatch.setattr(module, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(module, "record_fleet_event", lambda *args, **kwargs: None)
    text, _, payload = compare_runs(
        current_summary=pd.DataFrame(
            {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
        ),
        current_manifest=_question_comparison_input(tmp_path),
        questions=question,
    )
    expected = question.strip() or DEFAULT_COMPARISON_QUESTIONS
    assert text == "Provider comparison"
    assert captured == [payload.prompt]
    assert expected in captured[0] and payload.questions == expected
    assert '"label": "current"' in captured[0] and '"label": "prior"' in captured[0]
    assert '"monthly_TE": 0.03' in captured[0] and '"monthly_TE": 0.01' in captured[0]


@pytest.mark.parametrize("prior_theta,current_theta", [(0.2, 0.8), (1.0000001, 1.0000002)])
def test_dashboard_question_changes_actual_provider_prompt(
    monkeypatch, tmp_path, socket_connect_guard, prior_theta, current_theta
):
    import importlib
    from contextlib import nullcontext

    from test_dashboard_comparison_llm import FakeStreamlit

    import dashboard.components.comparison_llm as panel
    import pa_core.llm.provider as provider

    module = importlib.import_module("pa_core.llm.compare_runs")
    fake = FakeStreamlit(button_value=True)
    monkeypatch.setattr(panel, "st", fake)
    monkeypatch.setattr(panel, "default_api_key", lambda provider: "test-key")
    monkeypatch.setattr(panel, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(
        panel,
        "resolve_llm_provider_config",
        lambda **kwargs: LLMProviderConfig(
            provider_name="openai", credentials={"api_key": "test-key"}
        ),
    )
    monkeypatch.setattr(module, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(module, "record_fleet_event", lambda *args, **kwargs: None)
    captured = []

    class FakeProvider:
        def invoke(self, messages):
            assert len(messages) == 1
            assert messages[0].type == "human"
            captured.append(messages[0].content)
            return types.SimpleNamespace(content="Provider comparison")

    class FakeChatPromptTemplate:
        @staticmethod
        def from_messages(messages):
            assert messages == [("human", "{prompt}")]
            return FakeChatPromptTemplate()

        def __or__(self, client):
            class Chain:
                def invoke(self, payload):
                    return client.invoke(
                        [types.SimpleNamespace(type="human", content=payload["prompt"])]
                    )

            return Chain()

    fake_prompts = types.ModuleType("langchain_core.prompts")
    fake_prompts.ChatPromptTemplate = FakeChatPromptTemplate
    monkeypatch.setitem(sys.modules, "langchain_core.prompts", fake_prompts)
    monkeypatch.setattr(provider, "create_llm", lambda config: FakeProvider())
    manifest = _question_comparison_input(tmp_path, prior_theta, current_theta)
    expected_diff = f"config.theta_extpa: {prior_theta} -> {current_theta}"
    summary = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]})
    questions = ["Explain tracking error changes", "Explain downside risk changes"]
    payloads = []
    for question in questions:
        fake.session_state[f"{panel._QUESTIONS_KEY}::questions"] = question
        panel.render_comparison_llm_panel(
            summary_df=summary,
            manifest_data=manifest,
            run_key="questions",
        )
        identity = panel._comparison_identity(
            summary_df=summary,
            manifest_data=manifest,
            run_key="questions",
        )
        payloads.append(fake.session_state[f"comparison_payload::{identity}"])

    assert len(captured) == 2
    assert [payload.status for payload in payloads] == ["success", "success"]
    assert [payload.questions for payload in payloads] == questions
    assert [payload.prompt for payload in payloads] == captured
    assert all(expected_diff in payload.config_diff for payload in payloads)
    prompt_data = []
    for prompt, question in zip(captured, questions, strict=True):
        data, separator, question_block = prompt.partition("\n\nQuestions:\n")
        assert separator
        assert question_block == f"- {question}"
        prompt_data.append(data)
        current_data, prior_data = data.split("\n\nItem B:\n", maxsplit=1)
        assert '"label": "current"' in current_data
        assert '"monthly_TE": 0.03' in current_data
        assert '"monthly_CVaR": -0.05' in current_data
        assert '"label": "prior"' in prior_data
        assert '"monthly_TE": 0.01' in prior_data
        assert '"monthly_CVaR": -0.04' in prior_data
        assert expected_diff in prompt
    assert prompt_data[0] == prompt_data[1]
    assert captured[0] != captured[1]

    exports = [json.loads(item.data) for item in fake.downloads if item.mime == "application/json"]
    assert len(exports) == 2
    for export, payload, question in zip(exports, payloads, questions, strict=True):
        assert export["questions"] == question
        assert export["metric_catalog_a"] == payload.metric_catalog_a
        assert export["metric_catalog_b"] == payload.metric_catalog_b
        assert expected_diff in export["config_diff"]
    txt_exports = [item.data for item in fake.downloads if item.mime == "text/plain"]
    assert len(txt_exports) == 2
    assert all(expected_diff in export for export in txt_exports)
    assert socket_connect_guard[0] == []


def test_empty_question_fallback_uses_same_default(monkeypatch, tmp_path):
    import importlib
    from contextlib import nullcontext

    from pa_core.llm.compare_runs import DEFAULT_COMPARISON_QUESTIONS

    module = importlib.import_module("pa_core.llm.compare_runs")

    def fail(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(module, "_invoke_comparison_llm", fail)
    monkeypatch.setattr(module, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(module, "record_fleet_event", lambda *args, **kwargs: None)
    text, _, payload = compare_runs(
        current_summary=pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.03]}),
        current_manifest=_question_comparison_input(tmp_path),
        questions=" ",
    )
    assert text.startswith("Run-to-run comparison summary:")
    assert f"Questions: {DEFAULT_COMPARISON_QUESTIONS}" in text
    assert "Config differences:" in text and "Metric deltas:" in text
    assert payload.questions == DEFAULT_COMPARISON_QUESTIONS


def test_cli_nested_relative_output_round_trips_to_loader(monkeypatch, tmp_path):
    from pathlib import Path

    import yaml

    from pa_core.cli import main

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "sweep": {
                    "method": "grid",
                    "parameters": {"mu_H": {"values": [0.04]}},
                },
            }
        )
    )
    monkeypatch.chdir(tmp_path)
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            "runs/prior/Outputs.xlsx",
            "--seed",
            "123",
        ]
    )

    manifest_path = tmp_path / "runs" / "prior" / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["cli_args"]["output"] == "runs/prior/Outputs.xlsx"

    loaded, resolved_path = load_prior_summary(manifest, manifest_path=manifest_path)
    assert resolved_path == manifest_path.parent / "Outputs.xlsx"
    assert isinstance(loaded, pd.DataFrame)
    assert not loaded.empty
    assert "monthly_TE" in loaded.columns
    assert manifest["artifact_paths"] == {"output": "Outputs.xlsx"}


def test_cli_single_run_nested_relative_output_round_trips_to_loader(monkeypatch, tmp_path):
    from pathlib import Path

    import yaml

    from pa_core.cli import main

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "analysis_mode": "single_with_sensitivity",
            }
        )
    )
    monkeypatch.setattr(
        "pa_core.sim.sensitivity.one_factor_deltas", lambda *_a, **_k: pd.DataFrame()
    )
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_a, **_k: None)
    monkeypatch.chdir(tmp_path)
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            "runs/prior/Outputs.xlsx",
            "--seed",
            "123",
            "--sensitivity",
        ]
    )

    manifest_path = tmp_path / "runs" / "prior" / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["cli_args"]["output"] == "runs/prior/Outputs.xlsx"
    assert manifest["artifact_paths"] == {"output": "Outputs.xlsx"}

    loaded, resolved_path = load_prior_summary(manifest, manifest_path=manifest_path)
    assert resolved_path == manifest_path.parent / "Outputs.xlsx"
    assert isinstance(loaded, pd.DataFrame)
    assert not loaded.empty
    assert "monthly_TE" in loaded.columns


def test_different_cwd_dashboard_load_resolves_nested_relative_output(monkeypatch, tmp_path):
    import runpy
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    results_page = repo_root / "dashboard" / "pages" / "4_Results.py"
    module_dict = runpy.run_path(str(results_page), run_name="dashboard.pages.page_4_Results")
    prior_output_path_fn = module_dict["_prior_output_path"]
    check_availability = module_dict["_check_previous_run_availability"]

    cli_cwd = tmp_path / "cli_workspace"
    run_dir = cli_cwd / "runs" / "prior"
    run_dir.mkdir(parents=True)
    prior_output = run_dir / "Outputs.xlsx"
    pd.DataFrame({"monthly_TE": [0.02], "monthly_CVaR": [-0.03]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    cfg_path = cli_cwd / "cfg.yaml"
    cfg_path.write_text("N_SIMULATIONS: 1\n")
    manifest_path = run_dir / "manifest.json"
    monkeypatch.chdir(cli_cwd)
    ManifestWriter(Path("runs/prior/manifest.json")).write(
        config_path=cfg_path,
        data_files=[],
        seed=7,
        cli_args={"output": "runs/prior/Outputs.xlsx"},
        artifact_paths={"output": "runs/prior/Outputs.xlsx"},
    )
    prior_manifest = json.loads(manifest_path.read_text())
    assert prior_manifest["cli_args"]["output"] == "runs/prior/Outputs.xlsx"
    assert prior_manifest["artifact_paths"] == {"output": "Outputs.xlsx"}

    dashboard_cwd = tmp_path / "dashboard_workspace"
    dashboard_cwd.mkdir()
    monkeypatch.chdir(dashboard_cwd)

    assert prior_output_path_fn(prior_manifest, manifest_path) == prior_output
    loaded, resolved = load_prior_summary(prior_manifest, manifest_path=manifest_path)
    assert resolved == prior_output
    assert isinstance(loaded, pd.DataFrame)
    assert loaded["monthly_TE"].iloc[0] == pytest.approx(0.02)

    availability = check_availability({"previous_run": str(manifest_path)})
    assert availability.available is True
    assert availability.prior_manifest_path == manifest_path
    assert availability.message is None


def test_prior_output_resolution_supports_absolute_and_legacy_basename_manifests(
    monkeypatch, tmp_path
):
    import runpy
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    results_page = repo_root / "dashboard" / "pages" / "4_Results.py"
    module_dict = runpy.run_path(str(results_page), run_name="dashboard.pages.page_4_Results")
    prior_output_path_fn = module_dict["_prior_output_path"]

    run_dir = tmp_path / "runs" / "prior"
    run_dir.mkdir(parents=True)
    prior_output = run_dir / "Outputs.xlsx"
    pd.DataFrame({"monthly_TE": [0.025], "monthly_CVaR": [-0.035]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    manifest_path = run_dir / "manifest.json"

    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    # 1. Absolute path in cli_args / artifact_paths
    abs_manifest = {
        "cli_args": {"output": str(prior_output.resolve())},
        "artifact_paths": {"output": str(prior_output.resolve())},
    }
    assert prior_output_path_fn(abs_manifest, manifest_path) == prior_output.resolve()
    loaded_abs, path_abs = load_prior_summary(abs_manifest, manifest_path=manifest_path)
    assert path_abs == prior_output.resolve()
    assert isinstance(loaded_abs, pd.DataFrame)
    assert loaded_abs["monthly_TE"].iloc[0] == pytest.approx(0.025)

    # 2. Legacy manifest with only basename cli_args.output and no artifact_paths
    legacy_basename_manifest = {"cli_args": {"output": "Outputs.xlsx"}}
    assert prior_output_path_fn(legacy_basename_manifest, manifest_path) == prior_output
    loaded_legacy, path_legacy = load_prior_summary(
        legacy_basename_manifest, manifest_path=manifest_path
    )
    assert path_legacy == prior_output
    assert isinstance(loaded_legacy, pd.DataFrame)
    assert loaded_legacy["monthly_TE"].iloc[0] == pytest.approx(0.025)


def _load_offline_provider_client_class(
    monkeypatch: pytest.MonkeyPatch,
    provider_module: str,
    client_class: str,
) -> type:
    """Return the real provider client class, or an offline Anthropic BaseChatModel shim."""
    import importlib
    import importlib.util

    if importlib.util.find_spec(provider_module) is not None:
        return getattr(importlib.import_module(provider_module), client_class)

    if provider_module != "langchain_anthropic":
        provider_package = pytest.importorskip(provider_module)
        return getattr(provider_package, client_class)

    pytest.importorskip("langchain_core")
    from langchain_core.language_models.chat_models import BaseChatModel
    from pydantic import ConfigDict, SecretStr

    class _OfflineChatAnthropic(BaseChatModel):
        model_config = ConfigDict(extra="allow")
        model_name: str
        api_key: SecretStr
        max_tokens: int = 4096

        @property
        def _llm_type(self) -> str:
            return "anthropic-chat"

        def _get_request_payload(self, input_, *, stop=None, **kwargs):
            messages = self._convert_input(input_).to_messages()
            system_parts: list[str] = []
            serialized: list[dict[str, object]] = []
            for message in messages:
                if message.type == "system":
                    system_parts.append(str(message.content))
                elif message.type == "human":
                    serialized.append({"role": "user", "content": message.content})
                elif message.type == "ai":
                    serialized.append({"role": "assistant", "content": message.content})
                else:
                    serialized.append({"role": message.type, "content": message.content})
            payload: dict[str, object] = {
                "model": self.model_name,
                "max_tokens": self.max_tokens,
                "messages": serialized,
            }
            if system_parts:
                payload["system"] = "\n\n".join(system_parts)
            return payload

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise AssertionError("offline test must patch _generate before invoking")

    fake_anthropic = types.ModuleType("langchain_anthropic")
    fake_anthropic.ChatAnthropic = _OfflineChatAnthropic
    monkeypatch.setitem(sys.modules, "langchain_anthropic", fake_anthropic)
    return _OfflineChatAnthropic


def _extract_nonempty_user_turn(payload: dict[str, object], *, context: str) -> str:
    """Assert a serialized provider payload carries one nonempty user turn and return its text."""
    messages = payload.get("messages")
    assert isinstance(messages, list) and messages, f"{context}: expected nonempty messages"
    roles = [message.get("role") for message in messages if isinstance(message, dict)]
    assert roles == ["user"], f"{context}: expected ['user'], got {roles!r}"
    content = messages[0]["content"]
    if isinstance(content, list):
        (block,) = content
        assert block["type"] == "text"
        content = block["text"]
    assert isinstance(content, str) and content.strip(), f"{context}: expected nonempty user text"
    return content


@pytest.mark.parametrize("invocation_fails", [False, True], ids=["success", "fallback"])
@pytest.mark.parametrize("feature", ["compare", "config_chat"])
@pytest.mark.parametrize(
    ("provider", "provider_module", "client_class"),
    [
        ("openai", "langchain_openai", "ChatOpenAI"),
        ("anthropic", "langchain_anthropic", "ChatAnthropic"),
        ("azure_openai", "langchain_openai", "AzureChatOpenAI"),
    ],
    ids=["openai", "anthropic", "azure_openai"],
)
def test_weekly_review_send_an_explicit_user_turn_from_compare_and_config_chat(
    monkeypatch: pytest.MonkeyPatch,
    socket_connect_guard,
    project_root,
    tmp_path,
    provider: str,
    provider_module: str,
    client_class: str,
    feature: str,
    invocation_fails: bool,
) -> None:
    """Verify each dashboard's provider request, system-only failure contrast, and fallback UI."""
    client_type = _load_offline_provider_client_class(monkeypatch, provider_module, client_class)

    from langchain_core.messages import AIMessage, SystemMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    monkeypatch.setattr(llm_settings, "read_secret", lambda _name: None)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(tmp_path / "fleet.ndjson"))
    payloads: list[dict[str, object]] = []
    system_only_payloads: list[dict[str, object]] = []
    reply = "Offline comparison reply"
    if feature == "config_chat":
        reply = json.dumps(
            {
                "patch": {"set": {"n_simulations": 8000}},
                "summary": "Offline provider patch accepted.",
                "risk_flags": [],
            }
        )

    def capture_request(client, messages, **kwargs):
        payloads.append(client._get_request_payload(messages))
        if messages:
            system_only_payloads.append(
                client._get_request_payload([SystemMessage(content=str(messages[0].content))])
            )
        if invocation_fails:
            raise RuntimeError("Offline provider invocation failed")
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    monkeypatch.setattr(client_type, "_generate", capture_request)
    api_key = "offline-placeholder"
    azure_settings = (
        {
            "base_url": "https://portable-alpha.openai.azure.com",
            "api_version": "2024-10-21",
        }
        if provider == "azure_openai"
        else {}
    )

    if feature == "compare":
        from test_dashboard_comparison_llm import FakeStreamlit

        from dashboard.components import comparison_llm

        panel = FakeStreamlit(button_value=True)
        monkeypatch.setattr(comparison_llm, "st", panel)
        monkeypatch.setattr(comparison_llm, "default_provider", lambda: provider)
        run_key = "offline-invocation"
        question = "What changed?"
        panel.session_state[f"{comparison_llm._QUESTIONS_KEY}::{run_key}"] = question
        panel.session_state[f"{comparison_llm._API_KEY_KEY}::{run_key}::{provider}"] = api_key
        if azure_settings:
            panel.session_state[f"{comparison_llm._BASE_URL_KEY}::{run_key}"] = azure_settings[
                "base_url"
            ]
            panel.session_state[f"{comparison_llm._API_VERSION_KEY}::{run_key}"] = azure_settings[
                "api_version"
            ]
        comparison_llm.render_comparison_llm_panel(
            summary_df=pd.DataFrame(
                {"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.05]}
            ),
            manifest_data={"seed": 2},
            run_key=run_key,
            prior_summary_df=pd.DataFrame(
                {"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.04]}
            ),
            prior_manifest_data={"seed": 1},
        )
        (comparison,) = [
            value
            for key, value in panel.session_state.items()
            if key.startswith("comparison_payload::")
        ]
        expected_prompt = comparison.prompt
        fallback_notices = [
            message
            for kind, message in panel.messages
            if kind == "caption" and message.startswith("LLM fallback:")
        ]
        if invocation_fails:
            assert comparison.status == "fallback"
            assert comparison.error_category == "RuntimeError"
            assert fallback_notices == ["LLM fallback: fallback (RuntimeError)."]
            assert any(
                kind == "markdown"
                and message.startswith("Run-to-run comparison summary:")
                and "monthly_TE: prior=1.0000%, current=3.0000%, delta=+2.0000%" in message
                for kind, message in panel.messages
            )
        else:
            assert comparison.status == "success"
            assert comparison.error_category is None
            assert fallback_notices == []
            assert ("markdown", reply) in panel.messages
    else:
        from streamlit.testing.v1 import AppTest

        from pa_core.wizard_schema import AnalysisMode, get_default_config

        instruction = "increase simulations to 5000"
        wizard = AppTest.from_file(str(project_root / "dashboard/pages/3_Scenario_Wizard.py"))
        wizard.session_state["wizard_step"] = 1
        wizard.session_state["wizard_config"] = get_default_config(AnalysisMode.RETURNS)
        wizard.session_state["wizard_config_chat_provider"] = provider
        wizard.session_state[f"wizard_config_chat_api_key::{provider}"] = api_key
        for name, value in azure_settings.items():
            wizard.session_state[f"wizard_config_chat_{name}"] = value
        wizard.run(timeout=30)
        assert not wizard.exception
        wizard.text_area(key="wizard_config_chat_instruction").input(instruction)
        wizard.button(key="wizard_config_chat_preview_btn").click().run(timeout=30)

        assert not wizard.exception
        preview = wizard.session_state["wizard_config_chat_preview"]
        expected_simulations = 5000 if invocation_fails else 8000
        assert preview["patch"]["set"] == {"n_simulations": expected_simulations}
        assert ("llm_fallback_heuristic" in preview["risk_flags"]) == invocation_fails
        assert (
            any(warning.value == "Risk flags: llm_fallback_heuristic" for warning in wizard.warning)
            == invocation_fails
        )

    (payload,) = payloads
    content = _extract_nonempty_user_turn(payload, context=f"{provider} {feature}")
    if feature == "compare":
        assert content == expected_prompt
        assert content.endswith(f"Questions:\n- {question}")
    else:
        assert content.startswith("You are generating a wizard config patch.")
        assert content.endswith(f"Instruction:\n{instruction}")

    (system_only_payload,) = system_only_payloads
    with pytest.raises(AssertionError):
        _extract_nonempty_user_turn(
            system_only_payload, context=f"{provider} {feature} system-only"
        )
    if provider == "anthropic":
        assert system_only_payload["messages"] == []
    else:
        assert [message["role"] for message in system_only_payload["messages"]] == ["system"]
    assert socket_connect_guard[0] == []


def test_load_prior_summary_missing_workbook_returns_expected_path(tmp_path):
    run_dir = tmp_path / "runs" / "prior"
    run_dir.mkdir(parents=True)
    manifest_path = run_dir / "manifest.json"
    manifest = {
        "cli_args": {"output": "runs/prior/Outputs.xlsx"},
        "artifact_paths": {"output": "Outputs.xlsx"},
    }

    loaded, path = load_prior_summary(manifest, manifest_path=manifest_path)

    assert loaded is None
    assert path == run_dir / "Outputs.xlsx"


def test_load_prior_summary_legacy_absolute_cli_output_without_artifacts(monkeypatch, tmp_path):
    prior_output = tmp_path / "abs" / "prior.xlsx"
    prior_output.parent.mkdir()
    pd.DataFrame({"monthly_TE": [0.03]}).to_excel(prior_output, sheet_name="Summary", index=False)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    loaded, path = load_prior_summary(
        {"cli_args": {"output": str(prior_output)}},
        manifest_path=tmp_path / "manifests" / "manifest.json",
    )

    assert path == prior_output
    assert loaded["monthly_TE"].iloc[0] == pytest.approx(0.03)


def test_load_prior_summary_unreadable_workbook_propagates_read_error(tmp_path):
    run_dir = tmp_path / "prior"
    run_dir.mkdir()
    (run_dir / "Outputs.xlsx").write_text("not a workbook")
    manifest_path = run_dir / "manifest.json"

    with pytest.raises(Exception):
        load_prior_summary(
            {"artifact_paths": {"output": "Outputs.xlsx"}}, manifest_path=manifest_path
        )


def test_compare_runs_resolver_is_the_shared_manifest_rule(tmp_path):
    from pa_core.llm.compare_runs import _prior_output_path
    from pa_core.manifest import resolve_prior_output_path

    manifest_path = tmp_path / "runs" / "prior" / "manifest.json"
    for manifest in (
        {
            "cli_args": {"output": "runs/prior/Outputs.xlsx"},
            "artifact_paths": {"output": "Outputs.xlsx"},
        },
        {"cli_args": {"output": "legacy.xlsx"}},
        {"cli_args": {"output": str(tmp_path / "abs.xlsx")}},
        {"cli_args": {"output": "  "}},
        None,
    ):
        assert _prior_output_path(manifest, manifest_path=manifest_path) == (
            resolve_prior_output_path(manifest, manifest_path=manifest_path)
        )
