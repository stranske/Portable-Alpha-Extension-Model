import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pa_core.cli import main


@pytest.mark.parametrize(
    "read_error",
    [None, IndexError, ImportError, OSError, PermissionError, ValueError],
    ids=[
        "available",
        "index-error",
        "missing-engine",
        "io-error",
        "permission-error",
        "invalid-workbook",
    ],
)
def test_sweep_packet_passes_prev_diff(monkeypatch, tmp_path, read_error):
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "analysis_mode": "returns",
            }
        )
    )

    prev_summary = pd.DataFrame(
        {
            "Agent": ["Base"],
            "terminal_AnnReturn": [0.05],
            "monthly_AnnVol": [0.12],
            "terminal_ShortfallProb": [0.1],
        }
    )
    prev_output = tmp_path / "prev.xlsx"
    prev_summary.to_excel(prev_output, sheet_name="Summary", index=False)

    read_calls = []
    if read_error is not None:

        def unavailable_summary(path, *, sheet_name):
            read_calls.append((path, sheet_name))
            raise read_error("previous workbook unavailable")

        monkeypatch.setattr(pd, "read_excel", unavailable_summary)

    prev_manifest = {
        "cli_args": {"output": str(prev_output)},
        "config": {"N_SIMULATIONS": 1},
    }
    prev_manifest_path = tmp_path / "manifest.json"
    prev_manifest_path.write_text(json.dumps(prev_manifest))

    def _stub_run_parameter_sweep(*_args, **_kwargs):
        summary = pd.DataFrame(
            {
                "Agent": ["Base"],
                "terminal_AnnReturn": [0.06],
                "monthly_AnnVol": [0.11],
                "terminal_ShortfallProb": [0.08],
            }
        )
        return [{"summary": summary, "combination_id": 1}]

    def _stub_export_sweep_results(_results, filename="Sweep.xlsx", **_kwargs):
        Path(filename).write_text("stub")

    captured: dict[str, object] = {}

    def _stub_create_export_packet(**kwargs):
        captured.update(kwargs)
        return (str(tmp_path / "out.pptx"), str(tmp_path / "out.xlsx"))

    viz_stub = types.ModuleType("pa_core.viz")
    viz_stub.risk_return = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sharpe_ladder = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    viz_utils_stub = types.ModuleType("pa_core.viz.utils")
    viz_utils_stub.safe_to_numpy = lambda x: x
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz_stub)
    monkeypatch.setitem(sys.modules, "pa_core.viz.utils", viz_utils_stub)
    monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", _stub_run_parameter_sweep)
    monkeypatch.setattr(
        "pa_core.reporting.sweep_excel.export_sweep_results",
        _stub_export_sweep_results,
    )
    monkeypatch.setattr(
        "pa_core.reporting.export_packet.create_export_packet",
        _stub_create_export_packet,
    )

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "sweep.xlsx"

    main(
        [
            "--config",
            str(config_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
            "--prev-manifest",
            str(prev_manifest_path),
            "--packet",
        ]
    )

    assert "prev_summary_df" in captured
    assert "prev_manifest" in captured
    if read_error is None:
        pd.testing.assert_frame_equal(captured["prev_summary_df"], prev_summary)
    else:
        assert read_calls == [(str(prev_output), "Summary")]
        assert isinstance(captured["prev_summary_df"], pd.DataFrame)
        assert captured["prev_summary_df"].empty, (
            "unavailable summary must not invent prior metrics"
        )
        assert captured["prev_summary_df"].columns.empty
    assert captured["prev_manifest"] == prev_manifest


def test_sweep_packet_summary_includes_swept_parameters(monkeypatch, tmp_path):
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "analysis_mode": "returns",
            }
        )
    )

    def _stub_run_parameter_sweep(*_args, **_kwargs):
        summary = pd.DataFrame(
            {
                "Agent": ["Base"],
                "terminal_AnnReturn": [0.06],
                "monthly_AnnVol": [0.11],
                "terminal_ShortfallProb": [0.08],
            }
        )
        return [
            {"summary": summary, "combination_id": 1, "parameters": {"mu_H": 0.01}},
            {"summary": summary, "combination_id": 2, "parameters": {"mu_H": 0.02}},
        ]

    captured: dict[str, object] = {}

    def _stub_export_sweep_results(_results, filename="Sweep.xlsx", **_kwargs):
        Path(filename).write_text("stub")

    def _stub_create_export_packet(**kwargs):
        captured.update(kwargs)
        return (str(tmp_path / "out.pptx"), str(tmp_path / "out.xlsx"))

    viz_stub = types.ModuleType("pa_core.viz")
    viz_stub.risk_return = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sharpe_ladder = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    viz_utils_stub = types.ModuleType("pa_core.viz.utils")
    viz_utils_stub.safe_to_numpy = lambda x: x
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz_stub)
    monkeypatch.setitem(sys.modules, "pa_core.viz.utils", viz_utils_stub)
    monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", _stub_run_parameter_sweep)
    monkeypatch.setattr(
        "pa_core.reporting.sweep_excel.export_sweep_results",
        _stub_export_sweep_results,
    )
    monkeypatch.setattr(
        "pa_core.reporting.export_packet.create_export_packet",
        _stub_create_export_packet,
    )

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "sweep.xlsx"

    main(
        [
            "--config",
            str(config_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
            "--packet",
        ]
    )

    summary_df = captured["summary_df"]
    assert isinstance(summary_df, pd.DataFrame)
    assert "mu_H" in summary_df.columns
    assert set(summary_df["mu_H"].tolist()) == {0.01, 0.02}
    assert "Combination" in summary_df.columns


def test_packet_includes_stress_delta(monkeypatch, tmp_path):
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 2,
                "financing_mode": "broadcast",
                "analysis_mode": "single_with_sensitivity",
            }
        )
    )

    captured: dict[str, object] = {}

    def _stub_create_export_packet(**kwargs):
        captured.update(kwargs)
        return (str(tmp_path / "out.pptx"), str(tmp_path / "out.xlsx"))

    class _StubFig:
        def write_image(self, *_args, **_kwargs):
            return None

    fig = _StubFig()
    viz_stub = types.ModuleType("pa_core.viz")
    viz_stub.risk_return = types.SimpleNamespace(make=lambda _df: fig)
    viz_stub.sharpe_ladder = types.SimpleNamespace(make=lambda _df: fig)
    viz_stub.sunburst = types.SimpleNamespace(make=lambda _df: fig)
    viz_stub.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    viz_utils_stub = types.ModuleType("pa_core.viz.utils")
    viz_utils_stub.safe_to_numpy = lambda x: x
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz_stub)
    monkeypatch.setitem(sys.modules, "pa_core.viz.utils", viz_utils_stub)
    monkeypatch.setattr(
        "pa_core.reporting.export_packet.create_export_packet",
        _stub_create_export_packet,
    )
    monkeypatch.setattr(
        "pa_core.sim.sensitivity.one_factor_deltas",
        lambda *_args, **_kwargs: pd.DataFrame(),
    )

    monkeypatch.setattr("pa_core.agents.registry.build_from_config", lambda _cfg: object())
    monkeypatch.setattr("pa_core.reporting.export_to_excel", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "pa_core.sim.draw_financing_series",
        lambda *_args, **_kwargs: (
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
        ),
    )
    monkeypatch.setattr(
        "pa_core.sim.draw_joint_returns",
        lambda *_args, **_kwargs: (
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
        ),
    )
    monkeypatch.setattr(
        "pa_core.sim.covariance.build_cov_matrix",
        lambda *_args, **_kwargs: np.zeros((4, 4)),
    )
    monkeypatch.setattr(
        "pa_core.simulations.simulate_agents",
        lambda *_args, **_kwargs: {"Base": np.array([[0.01, 0.02]])},
    )

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "out.xlsx"

    main(
        [
            "--config",
            str(config_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
            "--stress-preset",
            "liquidity_squeeze",
            "--packet",
            "--sensitivity",
        ]
    )

    assert "stress_delta_df" in captured
    stress_delta_df = captured["stress_delta_df"]
    assert isinstance(stress_delta_df, pd.DataFrame)
    assert not stress_delta_df.empty
    assert "Agent" in stress_delta_df.columns


def test_stress_delta_written_to_output_workbook(monkeypatch, tmp_path):
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 2,
                "financing_mode": "broadcast",
                "analysis_mode": "single_with_sensitivity",
            }
        )
    )

    def _stub_export_to_excel(
        _inputs_dict,
        summary,
        _raw_returns_dict,
        filename="Outputs.xlsx",
        **_kwargs,
    ):
        summary.to_excel(filename, sheet_name="Summary", index=False)

    monkeypatch.setattr("pa_core.reporting.export_to_excel", _stub_export_to_excel)
    monkeypatch.setattr("pa_core.agents.registry.build_from_config", lambda _cfg: object())
    monkeypatch.setattr(
        "pa_core.sim.draw_financing_series",
        lambda *_args, **_kwargs: (
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
        ),
    )
    monkeypatch.setattr(
        "pa_core.sim.draw_joint_returns",
        lambda *_args, **_kwargs: (
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
        ),
    )
    monkeypatch.setattr(
        "pa_core.sim.covariance.build_cov_matrix",
        lambda *_args, **_kwargs: np.zeros((4, 4)),
    )
    monkeypatch.setattr(
        "pa_core.simulations.simulate_agents",
        lambda *_args, **_kwargs: {"Base": np.array([[0.01, 0.02]])},
    )

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "out.xlsx"

    summaries = [
        pd.DataFrame(
            {
                "Agent": ["ExternalPA", "ActiveExt", "InternalPA", "Total"],
                "monthly_TE": [0.05, 0.01, 0.02, 0.04],
                "monthly_BreachProb": [0.02, 0.06, 0.01, 0.07],
                "monthly_CVaR": [0.02, 0.025, 0.01, 0.04],
            }
        ),
        pd.DataFrame(
            {
                "Agent": ["ExternalPA", "ActiveExt", "InternalPA", "Total"],
                "monthly_TE": [0.06, 0.02, 0.03, 0.05],
                "monthly_BreachProb": [0.03, 0.08, 0.02, 0.09],
                "monthly_CVaR": [0.025, 0.03, 0.02, 0.05],
            }
        ),
    ]
    call_idx = {"count": 0}

    def _stub_summary_table(_returns_map, *, benchmark=None):
        idx = call_idx["count"]
        call_idx["count"] += 1
        return summaries[min(idx, len(summaries) - 1)]

    monkeypatch.setattr(
        "pa_core.sim.sensitivity.one_factor_deltas",
        lambda *_args, **_kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "pa_core.sensitivity.one_factor_deltas",
        lambda *_args, **_kwargs: pd.DataFrame(),
    )
    monkeypatch.setattr("pa_core.sim.metrics.summary_table", _stub_summary_table)

    main(
        [
            "--config",
            str(config_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
            "--stress-preset",
            "liquidity_squeeze",
            "--sensitivity",
        ]
    )

    stress_sheet = pd.read_excel(out_file, sheet_name="StressDelta")
    base_sheet = pd.read_excel(out_file, sheet_name="BaseSummary")
    stressed_sheet = pd.read_excel(out_file, sheet_name="StressedSummary")
    base_breaches = pd.read_excel(out_file, sheet_name="BaseBreaches")
    stressed_breaches = pd.read_excel(out_file, sheet_name="StressedBreaches")
    assert "Agent" in stress_sheet.columns
    assert "Agent" in base_sheet.columns
    assert "Agent" in stressed_sheet.columns
    assert "Driver" in base_breaches.columns
    assert "Driver" in stressed_breaches.columns


def _stub_sweep_packet_cli(monkeypatch, tmp_path, captured):
    """Shared stubs for sweep --packet CLI tests."""

    def _stub_run_parameter_sweep(*_args, **_kwargs):
        summary = pd.DataFrame(
            {
                "Agent": ["Base"],
                "terminal_AnnReturn": [0.06],
                "monthly_AnnVol": [0.11],
                "terminal_ShortfallProb": [0.08],
            }
        )
        return [{"summary": summary, "combination_id": 1}]

    def _stub_export_sweep_results(_results, filename="Sweep.xlsx", **_kwargs):
        Path(filename).write_text("stub")

    def _stub_create_export_packet(**kwargs):
        captured.update(kwargs)
        return (str(tmp_path / "out.pptx"), str(tmp_path / "out.xlsx"))

    viz_stub = types.ModuleType("pa_core.viz")
    viz_stub.risk_return = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sharpe_ladder = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    viz_utils_stub = types.ModuleType("pa_core.viz.utils")
    viz_utils_stub.safe_to_numpy = lambda x: x
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz_stub)
    monkeypatch.setitem(sys.modules, "pa_core.viz.utils", viz_utils_stub)
    monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", _stub_run_parameter_sweep)
    monkeypatch.setattr(
        "pa_core.reporting.sweep_excel.export_sweep_results",
        _stub_export_sweep_results,
    )
    monkeypatch.setattr(
        "pa_core.reporting.export_packet.create_export_packet",
        _stub_create_export_packet,
    )


@pytest.mark.parametrize(
    "prev_output_path",
    ["missing-prev.xlsx", "missing-directory/prev.xlsx"],
    ids=["missing-file", "missing-parent"],
)
@pytest.mark.parametrize("relative_output", [False, True], ids=["absolute", "relative"])
def test_sweep_packet_prev_summary_empty_when_prev_output_missing(
    monkeypatch, tmp_path, prev_output_path, relative_output
):
    # Relative output paths in a saved manifest are resolved from the manifest's directory.
    monkeypatch.chdir(tmp_path)
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "analysis_mode": "returns",
            }
        )
    )

    missing_prev_output = tmp_path / prev_output_path
    assert not missing_prev_output.exists()

    read_calls = []

    def _unexpected_read_excel(path, *, sheet_name):
        read_calls.append((path, sheet_name))
        raise FileNotFoundError("previous workbook does not exist")

    monkeypatch.setattr(pd, "read_excel", _unexpected_read_excel)
    prev_manifest = {
        "cli_args": {"output": prev_output_path if relative_output else str(missing_prev_output)},
        "config": {"N_SIMULATIONS": 2, "mu_H_annual": 0.05},
        "rng": {"seed": 42, "streams": {"market": "previous-market-stream"}},
    }
    prev_manifest_path = tmp_path / "manifest.json"
    prev_manifest_path.write_text(json.dumps(prev_manifest))

    captured: dict[str, object] = {}
    _stub_sweep_packet_cli(monkeypatch, tmp_path, captured)

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "sweep.xlsx"

    main(
        [
            "--config",
            str(config_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
            "--prev-manifest",
            str(prev_manifest_path),
            "--packet",
        ]
    )

    assert not missing_prev_output.exists()
    assert read_calls == [], "missing previous output must be skipped before workbook loading"
    assert "prev_summary_df" in captured
    assert isinstance(captured["prev_summary_df"], pd.DataFrame)
    assert captured["prev_summary_df"].empty
    assert captured["prev_summary_df"].columns.empty
    pd.testing.assert_frame_equal(captured["prev_summary_df"], pd.DataFrame())
    # Missing prior metrics must not clear or reuse the current sweep summary.
    pd.testing.assert_frame_equal(
        captured["summary_df"],
        pd.DataFrame(
            {
                "Agent": ["Base"],
                "terminal_AnnReturn": [0.06],
                "monthly_AnnVol": [0.11],
                "terminal_ShortfallProb": [0.08],
            }
        ).assign(Combination="Run1"),
    )
    assert captured["prev_summary_df"] is not captured["summary_df"]
    assert captured["prev_manifest"] == prev_manifest


def _extract_titled_slide_rows(prs, slide_title: str) -> list[dict[str, str]] | None:
    for slide in prs.slides:
        texts = [shape.text for shape in slide.shapes if shape.has_text_frame]
        if any(slide_title in text for text in texts):
            tables = [shape.table for shape in slide.shapes if shape.has_table]
            assert tables, f"Expected table on '{slide_title}' slide"
            table = tables[0]
            headers = [table.cell(0, c).text for c in range(len(table.columns))]
            return [
                {headers[c]: table.cell(r, c).text for c in range(len(table.columns))}
                for r in range(1, len(table.rows))
            ]
    return None


@pytest.mark.parametrize("mode", ["single", "sweep"])
@pytest.mark.parametrize("output_name", ["Outputs.xlsx", " Outputs.xlsx"], ids=["plain", "space"])
def test_cli_prev_manifest_prefers_manifest_artifact_over_decoy_across_cwd(
    monkeypatch, tmp_path, capsys, mode, output_name
):
    from pptx import Presentation

    from pa_core.reporting import console as reporting_console

    prior_cwd = tmp_path / "prior_workspace"
    prior_cwd.mkdir()
    other_cwd = tmp_path / "other_workspace"
    other_cwd.mkdir()

    analysis_mode = "single_with_sensitivity" if mode == "single" else "returns"
    prior_cfg = tmp_path / f"prior_{mode}.yaml"
    prior_cfg.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 2,
                "financing_mode": "broadcast",
                "analysis_mode": analysis_mode,
                "mu_H_annual": 0.04,
            }
        )
    )
    curr_cfg = tmp_path / f"curr_{mode}.yaml"
    curr_cfg.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 2,
                "financing_mode": "broadcast",
                "analysis_mode": analysis_mode,
                "mu_H_annual": 0.06,
            }
        )
    )

    expected_metrics = {
        "terminal_AnnReturn": (0.05, 0.07, 0.02),
        "monthly_AnnVol": (0.12, 0.11, -0.01),
        "terminal_ShortfallProb": (0.10, 0.08, -0.02),
        "monthly_TE": (0.02, 0.045, 0.025),
    }
    prior_summary = pd.DataFrame(
        {
            "Agent": ["Total"],
            **{metric: [vals[0]] for metric, vals in expected_metrics.items()},
        }
    )
    curr_summary = pd.DataFrame(
        {
            "Agent": ["Total"],
            **{metric: [vals[1]] for metric, vals in expected_metrics.items()},
        }
    )
    decoy_summary = pd.DataFrame(
        {
            "Agent": ["Total"],
            **{metric: [0.99] for metric in expected_metrics},
        }
    )

    run_state = {"call": 0}
    raw_returns = {"Total": pd.DataFrame({"m1": [0.01], "m2": [0.02]})}

    def _stub_run_single(cfg, _idx, opts):
        summary = prior_summary.copy() if opts.seed == 101 else curr_summary.copy()
        return types.SimpleNamespace(
            returns={"Total": np.array([[0.01, 0.02]])},
            summary=summary,
            manifest={"seed": opts.seed},
            inputs={},
            raw_returns=raw_returns,
        )

    def _stub_run_parameter_sweep(*_args, **_kwargs):
        summary = prior_summary.copy() if run_state["call"] == 0 else curr_summary.copy()
        run_state["call"] += 1
        return [{"summary": summary, "combination_id": 1}]

    def _stub_export_sweep_results(results, filename="Sweep.xlsx", **_kwargs):
        frames = [
            res["summary"].assign(Combination=f"Run{res['combination_id']}") for res in results
        ]
        pd.concat(frames, ignore_index=True).to_excel(filename, sheet_name="Summary", index=False)

    def _stub_export_to_excel(
        _inputs_dict,
        summary_df,
        _raw_returns_dict,
        filename="Outputs.xlsx",
        **_kwargs,
    ):
        summary_df.to_excel(filename, sheet_name="Summary", index=False)

    viz_stub = types.ModuleType("pa_core.viz")
    viz_stub.risk_return = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sharpe_ladder = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sunburst = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    viz_utils_stub = types.ModuleType("pa_core.viz.utils")
    viz_utils_stub.safe_to_numpy = lambda x: x
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz_stub)
    monkeypatch.setitem(sys.modules, "pa_core.viz.utils", viz_utils_stub)
    monkeypatch.setattr("pa_core.reporting.export_packet._add_chart_slide", lambda *_a, **_k: None)
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_a, **_k: None)
    monkeypatch.setenv("COLUMNS", "200")

    console_diff_calls: list[tuple[pd.DataFrame | None, pd.DataFrame | None]] = []
    real_print_run_diff = reporting_console.print_run_diff

    def _spy_print_run_diff(cfg_diff_df, metric_diff_df, *, max_rows=8):
        console_diff_calls.append(
            (
                cfg_diff_df.copy() if cfg_diff_df is not None else None,
                metric_diff_df.copy() if metric_diff_df is not None else None,
            )
        )
        return real_print_run_diff(cfg_diff_df, metric_diff_df, max_rows=max_rows)

    monkeypatch.setattr(reporting_console, "print_run_diff", _spy_print_run_diff)

    if mode == "single":
        monkeypatch.setattr("pa_core.facade.run_single", _stub_run_single)
        monkeypatch.setattr("pa_core.reporting.export_to_excel", _stub_export_to_excel)
        monkeypatch.setattr("pa_core.sensitivity.one_factor_deltas", lambda *_a, **_k: {})
    else:
        monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", _stub_run_parameter_sweep)
        monkeypatch.setattr(
            "pa_core.reporting.sweep_excel.export_sweep_results",
            _stub_export_sweep_results,
        )

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"

    mode_flags = ["--sensitivity"] if mode == "single" else []

    # 1. Write prior run using a nested relative output path.
    prior_output = f"runs/prior/{output_name}"
    monkeypatch.chdir(prior_cwd)
    main(
        [
            "--config",
            str(prior_cfg),
            "--index",
            str(idx_csv),
            "--output",
            prior_output,
            "--seed",
            "101",
            *mode_flags,
        ]
    )
    capsys.readouterr()

    prior_manifest_path = prior_cwd / "runs" / "prior" / "manifest.json"
    assert prior_manifest_path.is_file()
    prior_manifest = json.loads(prior_manifest_path.read_text())
    assert prior_manifest["cli_args"]["output"] == prior_output
    assert prior_manifest["artifact_paths"] == {"output": output_name}

    # 2. Switch directories and plant a decoy workbook with TE=0.99 at the original relative CLI path.
    monkeypatch.chdir(other_cwd)
    decoy_path = other_cwd / prior_output
    decoy_path.parent.mkdir(parents=True, exist_ok=True)
    decoy_df = decoy_summary.assign(Combination="Run1") if mode == "sweep" else decoy_summary
    decoy_df.to_excel(decoy_path, sheet_name="Summary", index=False)

    curr_output = other_cwd / f"current_{mode}.xlsx"
    main(
        [
            "--config",
            str(curr_cfg),
            "--index",
            str(idx_csv),
            "--output",
            str(curr_output),
            "--prev-manifest",
            str(prior_manifest_path),
            "--seed",
            "202",
            "--packet",
            *mode_flags,
        ]
    )

    stdout = capsys.readouterr().out
    if mode == "sweep":
        assert "Parameter sweep export packet created" in stdout
    else:
        assert "Export packet created" in stdout
        assert "Parameter sweep export packet created" not in stdout
    assert "Config Changes vs Previous" in stdout
    assert "Metric Changes vs Previous" in stdout
    assert "0.9900" not in stdout

    # Verify the console diff payload and rendered rows match the expected previous metrics.
    assert len(console_diff_calls) == 1
    console_cfg_diff, console_metric_diff = console_diff_calls[0]
    assert isinstance(console_cfg_diff, pd.DataFrame)
    mu_cfg_console = console_cfg_diff[console_cfg_diff["Parameter"] == "mu_H_annual"]
    assert len(mu_cfg_console) == 1
    assert mu_cfg_console["Previous"].iloc[0] == pytest.approx(0.04)
    assert mu_cfg_console["Current"].iloc[0] == pytest.approx(0.06)

    assert isinstance(console_metric_diff, pd.DataFrame)
    assert set(console_metric_diff["Metric"]) == set(expected_metrics)
    for metric, (prev_val, curr_val, delta_val) in expected_metrics.items():
        metric_rows = console_metric_diff[console_metric_diff["Metric"] == metric]
        assert len(metric_rows) == 1
        assert metric_rows["Previous"].iloc[0] == pytest.approx(prev_val)
        assert metric_rows["Current"].iloc[0] == pytest.approx(curr_val)
        assert metric_rows["Delta"].iloc[0] == pytest.approx(delta_val)
        assert metric_rows["Agent"].iloc[0] == "Total"
        if mode == "sweep":
            assert metric_rows["Combination"].iloc[0] == "Run1"

        row_pattern = re.compile(
            rf"{re.escape(metric)}.*{re.escape(f'{curr_val:.4f}')}.*"
            rf"{re.escape(f'{prev_val:.4f}')}.*{re.escape(f'{delta_val:+.4f}')}"
        )
        assert any(row_pattern.search(line) for line in stdout.splitlines()), (
            f"Expected console diff row for {metric} in stdout:\n{stdout}"
        )

    if mode == "sweep":
        packet_excel = other_cwd / f"current_{mode}_packet.xlsx"
        packet_pptx = other_cwd / f"current_{mode}_packet.pptx"
    else:
        packet_excel = other_cwd / f"current_{mode}.xlsx"
        packet_pptx = other_cwd / f"current_{mode}.pptx"

    assert packet_excel.is_file()
    assert packet_pptx.is_file()

    # Verify packet Excel diff sheets built by export_packet.py:155-158.
    config_diff_df = pd.read_excel(packet_excel, sheet_name="ConfigDiff")
    mu_cfg_excel = config_diff_df[config_diff_df["Parameter"] == "mu_H_annual"]
    assert len(mu_cfg_excel) == 1
    assert mu_cfg_excel["Previous"].iloc[0] == pytest.approx(0.04)
    assert mu_cfg_excel["Current"].iloc[0] == pytest.approx(0.06)

    metric_diff_df = pd.read_excel(packet_excel, sheet_name="MetricDiff")
    assert set(metric_diff_df["Metric"]) == set(expected_metrics)
    for metric, (prev_val, curr_val, delta_val) in expected_metrics.items():
        metric_rows = metric_diff_df[metric_diff_df["Metric"] == metric]
        assert len(metric_rows) == 1
        assert metric_rows["Previous"].iloc[0] == pytest.approx(prev_val)
        assert metric_rows["Current"].iloc[0] == pytest.approx(curr_val)
        assert metric_rows["Delta"].iloc[0] == pytest.approx(delta_val)
        assert metric_rows["Previous"].iloc[0] != pytest.approx(0.99)
        assert metric_rows["Agent"].iloc[0] == "Total"
        if mode == "sweep":
            assert metric_rows["Combination"].iloc[0] == "Run1"

    # Verify packet PPTX diff slides built by export_packet.py:239-240.
    prs = Presentation(str(packet_pptx))
    cfg_slide_rows = _extract_titled_slide_rows(prs, "Config Changes")
    assert cfg_slide_rows is not None, "Expected 'Config Changes' slide in packet PPTX"
    mu_cfg_slide = [row for row in cfg_slide_rows if row.get("Parameter") == "mu_H_annual"]
    assert len(mu_cfg_slide) == 1
    assert mu_cfg_slide[0]["Previous"] == "0.040"
    assert mu_cfg_slide[0]["Current"] == "0.060"

    metric_slide_rows = _extract_titled_slide_rows(prs, "Metric Changes")
    assert metric_slide_rows is not None, "Expected 'Metric Changes' slide in packet PPTX"
    assert {row.get("Metric") for row in metric_slide_rows} == set(expected_metrics)
    for metric, (prev_val, curr_val, delta_val) in expected_metrics.items():
        matching_rows = [row for row in metric_slide_rows if row.get("Metric") == metric]
        assert len(matching_rows) == 1
        assert matching_rows[0]["Previous"] == f"{prev_val:.3f}"
        assert matching_rows[0]["Current"] == f"{curr_val:.3f}"
        assert matching_rows[0]["Delta"] == f"{delta_val:.3f}"
        assert matching_rows[0]["Agent"] == "Total"
        if mode == "sweep":
            assert matching_rows[0]["Combination"] == "Run1"
    assert all(cell != "0.990" for row in metric_slide_rows for cell in row.values())


@pytest.mark.parametrize("mode", ["single", "sweep"])
def test_cli_prev_manifest_missing_artifact_never_falls_back_to_decoy(
    monkeypatch, tmp_path, capsys, mode
):
    from pptx import Presentation

    from pa_core.reporting import export_packet as reporting_export_packet

    prior_cwd = tmp_path / "prior_workspace"
    prior_cwd.mkdir()
    other_cwd = tmp_path / "other_workspace"
    other_cwd.mkdir()

    analysis_mode = "single_with_sensitivity" if mode == "single" else "returns"
    cfg_path = tmp_path / f"cfg_{mode}.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 2,
                "financing_mode": "broadcast",
                "analysis_mode": analysis_mode,
            }
        )
    )

    prior_dir = prior_cwd / "runs" / "prior"
    prior_dir.mkdir(parents=True)
    prior_manifest_path = prior_dir / "manifest.json"
    prior_manifest = {
        "artifact_paths": {"output": "Outputs.xlsx"},
        "cli_args": {"output": "runs/prior/Outputs.xlsx"},
        "config": {"N_SIMULATIONS": 1},
    }
    prior_manifest_path.write_text(json.dumps(prior_manifest))
    assert not (prior_dir / "Outputs.xlsx").exists()

    decoy_path = other_cwd / "runs" / "prior" / "Outputs.xlsx"
    decoy_path.parent.mkdir(parents=True)
    decoy_df = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.99]})
    if mode == "sweep":
        decoy_df = decoy_df.assign(Combination="Run1")
    decoy_df.to_excel(decoy_path, sheet_name="Summary", index=False)

    captured: dict[str, object] = {}
    real_create_export_packet = reporting_export_packet.create_export_packet

    def _spy_create_export_packet(**kwargs):
        captured.update(kwargs)
        return real_create_export_packet(**kwargs)

    viz_stub = types.ModuleType("pa_core.viz")
    viz_stub.risk_return = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sharpe_ladder = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sunburst = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    viz_utils_stub = types.ModuleType("pa_core.viz.utils")
    viz_utils_stub.safe_to_numpy = lambda x: x
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz_stub)
    monkeypatch.setitem(sys.modules, "pa_core.viz.utils", viz_utils_stub)
    monkeypatch.setattr("pa_core.reporting.export_packet._add_chart_slide", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "pa_core.reporting.export_packet.create_export_packet",
        _spy_create_export_packet,
    )
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_a, **_k: None)

    curr_summary = pd.DataFrame(
        {
            "Agent": ["Total"],
            "terminal_AnnReturn": [0.07],
            "monthly_AnnVol": [0.11],
            "terminal_ShortfallProb": [0.08],
            "monthly_TE": [0.04],
        }
    )
    if mode == "single":
        monkeypatch.setattr(
            "pa_core.facade.run_single",
            lambda *_a, **_k: types.SimpleNamespace(
                returns={"Total": np.array([[0.01, 0.02]])},
                summary=curr_summary.copy(),
                manifest={"seed": 202},
                inputs={},
                raw_returns={"Total": pd.DataFrame({"m1": [0.01]})},
            ),
        )
        monkeypatch.setattr("pa_core.reporting.export_to_excel", lambda *_a, **_k: None)
        monkeypatch.setattr("pa_core.sensitivity.one_factor_deltas", lambda *_a, **_k: {})
    else:
        monkeypatch.setattr(
            "pa_core.sweep.run_parameter_sweep",
            lambda *_a, **_k: [{"summary": curr_summary.copy(), "combination_id": 1}],
        )
        monkeypatch.setattr(
            "pa_core.reporting.sweep_excel.export_sweep_results",
            lambda _r, filename="Sweep.xlsx", **_k: Path(filename).write_text("stub"),
        )

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    monkeypatch.chdir(other_cwd)

    mode_flags = ["--sensitivity"] if mode == "single" else []
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(other_cwd / f"curr_{mode}.xlsx"),
            "--prev-manifest",
            str(prior_manifest_path),
            "--packet",
            *mode_flags,
        ]
    )

    stdout = capsys.readouterr().out
    assert "Metric Changes vs Previous" not in stdout
    assert "0.9900" not in stdout
    assert isinstance(captured["prev_summary_df"], pd.DataFrame)
    assert captured["prev_summary_df"].empty, "decoy at cli_args.output must never win"
    assert captured["prev_manifest"] == prior_manifest

    if mode == "sweep":
        packet_excel = other_cwd / f"curr_{mode}_packet.xlsx"
        packet_pptx = other_cwd / f"curr_{mode}_packet.pptx"
    else:
        packet_excel = other_cwd / f"curr_{mode}.xlsx"
        packet_pptx = other_cwd / f"curr_{mode}.pptx"

    assert packet_excel.is_file()
    assert packet_pptx.is_file()
    with pd.ExcelFile(packet_excel) as workbook:
        assert "MetricDiff" not in workbook.sheet_names
    prs = Presentation(str(packet_pptx))
    assert _extract_titled_slide_rows(prs, "Metric Changes") is None


@pytest.mark.parametrize(
    "corrupt_kind",
    [
        "truncated-zip",
        "corrupt-xml",
        "missing-sheet-name",
        "corrupt-deflate",
        "missing-summary-sheet",
    ],
)
@pytest.mark.parametrize("mode", ["single", "sweep"])
def test_cli_prev_manifest_unreadable_workbook_preserves_config_diff_and_ignores_decoy(
    monkeypatch, tmp_path, capsys, mode, corrupt_kind
):
    import zipfile

    from pptx import Presentation

    from pa_core.reporting import export_packet as reporting_export_packet

    prior_cwd = tmp_path / "prior_workspace"
    prior_cwd.mkdir()
    other_cwd = tmp_path / "other_workspace"
    other_cwd.mkdir()

    analysis_mode = "single_with_sensitivity" if mode == "single" else "returns"
    cfg_path = tmp_path / f"cfg_unreadable_{mode}.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 2,
                "financing_mode": "broadcast",
                "analysis_mode": analysis_mode,
                "mu_H_annual": 0.06,
            }
        )
    )

    prior_dir = prior_cwd / "runs" / "prior"
    prior_dir.mkdir(parents=True)
    prior_workbook = prior_dir / "Outputs.xlsx"
    if corrupt_kind == "truncated-zip":
        # Truncated zip header causes openpyxl/pandas to raise zipfile.BadZipFile.
        prior_workbook.write_bytes(b"PK\x03\x04corruptzip")
    elif corrupt_kind in {"corrupt-xml", "missing-sheet-name"}:
        seed_workbook = prior_dir / "seed.xlsx"
        pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]}).to_excel(
            seed_workbook, sheet_name="Summary", index=False, engine="openpyxl"
        )
        with (
            zipfile.ZipFile(seed_workbook, "r") as zin,
            zipfile.ZipFile(prior_workbook, "w") as zout,
        ):
            for item in zin.infolist():
                data = zin.read(item)
                if item.filename == "xl/workbook.xml":
                    if corrupt_kind == "missing-sheet-name":
                        # openpyxl raises TypeError for a sheet without a name.
                        assert b'name="Summary"' in data
                        data = data.replace(b'name="Summary"', b"", 1)
                    else:
                        data = b"<broken-xml"
                zout.writestr(item, data)
        seed_workbook.unlink()
    elif corrupt_kind == "missing-summary-sheet":
        # Valid workbook missing the Summary sheet causes pandas to raise ValueError.
        pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]}).to_excel(
            prior_workbook, sheet_name="Other", index=False
        )
    else:
        # Valid zip container with a corrupted deflate stream causes zlib.error.
        seed_workbook = prior_dir / "seed.xlsx"
        pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]}).to_excel(
            seed_workbook, sheet_name="Summary", index=False
        )
        raw = bytearray(seed_workbook.read_bytes())
        marker = raw.find(b"xl/workbook.xml")
        assert marker != -1
        raw[marker + 20] ^= 0xFF
        prior_workbook.write_bytes(bytes(raw))
        seed_workbook.unlink()
    prior_manifest_path = prior_dir / "manifest.json"
    prior_manifest = {
        "artifact_paths": {"output": "Outputs.xlsx"},
        "cli_args": {"output": "runs/prior/Outputs.xlsx"},
        "config": {"N_SIMULATIONS": 1, "mu_H_annual": 0.04},
    }
    prior_manifest_path.write_text(json.dumps(prior_manifest))

    decoy_path = other_cwd / "runs" / "prior" / "Outputs.xlsx"
    decoy_path.parent.mkdir(parents=True)
    decoy_df = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.99]})
    if mode == "sweep":
        decoy_df = decoy_df.assign(Combination="Run1")
    decoy_df.to_excel(decoy_path, sheet_name="Summary", index=False)

    captured: dict[str, object] = {}
    real_create_export_packet = reporting_export_packet.create_export_packet

    def _spy_create_export_packet(**kwargs):
        captured.update(kwargs)
        return real_create_export_packet(**kwargs)

    viz_stub = types.ModuleType("pa_core.viz")
    viz_stub.risk_return = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sharpe_ladder = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sunburst = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    viz_utils_stub = types.ModuleType("pa_core.viz.utils")
    viz_utils_stub.safe_to_numpy = lambda x: x
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz_stub)
    monkeypatch.setitem(sys.modules, "pa_core.viz.utils", viz_utils_stub)
    monkeypatch.setattr("pa_core.reporting.export_packet._add_chart_slide", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "pa_core.reporting.export_packet.create_export_packet",
        _spy_create_export_packet,
    )
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_a, **_k: None)

    curr_summary = pd.DataFrame(
        {
            "Agent": ["Total"],
            "terminal_AnnReturn": [0.07],
            "monthly_AnnVol": [0.11],
            "terminal_ShortfallProb": [0.08],
            "monthly_TE": [0.04],
        }
    )
    if mode == "single":
        monkeypatch.setattr(
            "pa_core.facade.run_single",
            lambda *_a, **_k: types.SimpleNamespace(
                returns={"Total": np.array([[0.01, 0.02]])},
                summary=curr_summary.copy(),
                manifest={"seed": 202},
                inputs={},
                raw_returns={"Total": pd.DataFrame({"m1": [0.01]})},
            ),
        )
        monkeypatch.setattr("pa_core.reporting.export_to_excel", lambda *_a, **_k: None)
        monkeypatch.setattr("pa_core.sensitivity.one_factor_deltas", lambda *_a, **_k: {})
    else:
        monkeypatch.setattr(
            "pa_core.sweep.run_parameter_sweep",
            lambda *_a, **_k: [{"summary": curr_summary.copy(), "combination_id": 1}],
        )
        monkeypatch.setattr(
            "pa_core.reporting.sweep_excel.export_sweep_results",
            lambda _r, filename="Sweep.xlsx", **_k: Path(filename).write_text("stub"),
        )

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    monkeypatch.chdir(other_cwd)

    mode_flags = ["--sensitivity"] if mode == "single" else []
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(other_cwd / f"curr_unreadable_{mode}.xlsx"),
            "--prev-manifest",
            str(prior_manifest_path),
            "--seed",
            "202",
            "--packet",
            *mode_flags,
        ]
    )

    stdout = capsys.readouterr().out
    assert "Config Changes vs Previous" in stdout
    assert "Metric Changes vs Previous" not in stdout
    assert "0.9900" not in stdout
    assert isinstance(captured["prev_summary_df"], pd.DataFrame)
    assert captured["prev_summary_df"].empty
    assert captured["prev_manifest"] == prior_manifest

    if mode == "sweep":
        packet_excel = other_cwd / f"curr_unreadable_{mode}_packet.xlsx"
        packet_pptx = other_cwd / f"curr_unreadable_{mode}_packet.pptx"
    else:
        packet_excel = other_cwd / f"curr_unreadable_{mode}.xlsx"
        packet_pptx = other_cwd / f"curr_unreadable_{mode}.pptx"

    assert packet_excel.is_file()
    assert packet_pptx.is_file()
    with pd.ExcelFile(packet_excel) as workbook:
        assert "ConfigDiff" in workbook.sheet_names
        assert "MetricDiff" not in workbook.sheet_names
    config_diff_df = pd.read_excel(packet_excel, sheet_name="ConfigDiff")
    mu_cfg_excel = config_diff_df[config_diff_df["Parameter"] == "mu_H_annual"]
    assert len(mu_cfg_excel) == 1
    assert mu_cfg_excel["Previous"].iloc[0] == pytest.approx(0.04)
    assert mu_cfg_excel["Current"].iloc[0] == pytest.approx(0.06)

    prs = Presentation(str(packet_pptx))
    cfg_slide_rows = _extract_titled_slide_rows(prs, "Config Changes")
    assert cfg_slide_rows is not None
    mu_cfg_slide = [row for row in cfg_slide_rows if row.get("Parameter") == "mu_H_annual"]
    assert len(mu_cfg_slide) == 1
    assert mu_cfg_slide[0]["Previous"] == "0.040"
    assert mu_cfg_slide[0]["Current"] == "0.060"
    assert _extract_titled_slide_rows(prs, "Metric Changes") is None


def test_cli_prev_manifest_unreadable_binary_manifest_degrades_gracefully(monkeypatch, tmp_path):
    cfg_path = tmp_path / "cfg_binary_manifest.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "analysis_mode": "returns",
            }
        )
    )

    corrupt_manifest = tmp_path / "corrupt_manifest.json"
    corrupt_manifest.write_bytes(b"\xff\xfe\x00\x00not-utf8")

    captured: dict[str, object] = {}

    def _stub_run_parameter_sweep(*_args, **_kwargs):
        summary = pd.DataFrame(
            {
                "Agent": ["Base"],
                "terminal_AnnReturn": [0.06],
                "monthly_AnnVol": [0.11],
                "terminal_ShortfallProb": [0.08],
            }
        )
        return [{"summary": summary, "combination_id": 1}]

    def _stub_create_export_packet(**kwargs):
        captured.update(kwargs)
        return (str(tmp_path / "out.pptx"), str(tmp_path / "out.xlsx"))

    viz_stub = types.ModuleType("pa_core.viz")
    viz_stub.risk_return = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.sharpe_ladder = types.SimpleNamespace(make=lambda _df: object())
    viz_stub.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    viz_utils_stub = types.ModuleType("pa_core.viz.utils")
    viz_utils_stub.safe_to_numpy = lambda x: x
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz_stub)
    monkeypatch.setitem(sys.modules, "pa_core.viz.utils", viz_utils_stub)
    monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", _stub_run_parameter_sweep)
    monkeypatch.setattr(
        "pa_core.reporting.sweep_excel.export_sweep_results",
        lambda _r, filename="Sweep.xlsx", **_k: Path(filename).write_text("stub"),
    )
    monkeypatch.setattr(
        "pa_core.reporting.export_packet.create_export_packet",
        _stub_create_export_packet,
    )

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(tmp_path / "sweep.xlsx"),
            "--prev-manifest",
            str(corrupt_manifest),
            "--packet",
        ]
    )

    assert captured["prev_manifest"] is None
    assert isinstance(captured["prev_summary_df"], pd.DataFrame)
    assert captured["prev_summary_df"].empty


def test_cli_relative_prev_manifest_path_prefers_manifest_artifact_over_decoy(
    monkeypatch, tmp_path
):
    prior_cwd = tmp_path / "prior_workspace"
    prior_dir = prior_cwd / "runs" / "prior"
    prior_dir.mkdir(parents=True)
    other_cwd = tmp_path / "other_workspace"
    other_cwd.mkdir()

    expected_prior = pd.DataFrame(
        {
            "Agent": ["Total"],
            "terminal_AnnReturn": [0.05],
            "monthly_AnnVol": [0.12],
            "terminal_ShortfallProb": [0.10],
            "monthly_TE": [0.02],
        }
    )
    expected_prior.to_excel(prior_dir / "Outputs.xlsx", sheet_name="Summary", index=False)
    prior_manifest = {
        "artifact_paths": {"output": "Outputs.xlsx"},
        "cli_args": {"output": "runs/prior/Outputs.xlsx"},
        "config": {"N_SIMULATIONS": 1, "mu_H_annual": 0.04},
    }
    (prior_dir / "manifest.json").write_text(json.dumps(prior_manifest))

    # Plant a decoy at the original relative cli_args.output path inside other_cwd.
    decoy_path = other_cwd / "runs" / "prior" / "Outputs.xlsx"
    decoy_path.parent.mkdir(parents=True)
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.99]}).to_excel(
        decoy_path, sheet_name="Summary", index=False
    )

    cfg_path = tmp_path / "cfg_rel_prev.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "analysis_mode": "returns",
                "mu_H_annual": 0.06,
            }
        )
    )

    captured: dict[str, object] = {}
    _stub_sweep_packet_cli(monkeypatch, tmp_path, captured)

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    monkeypatch.chdir(other_cwd)

    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(other_cwd / "sweep.xlsx"),
            "--prev-manifest",
            "../prior_workspace/runs/prior/manifest.json",
            "--packet",
        ]
    )

    assert captured["prev_manifest"] == prior_manifest
    assert isinstance(captured["prev_summary_df"], pd.DataFrame)
    pd.testing.assert_frame_equal(captured["prev_summary_df"], expected_prior)
