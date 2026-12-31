"""CLI packet diff behavior when a prior manifest is supplied.

First-run committee packet export without ``--prev-manifest`` is covered in
``tests/test_cli_packet_first_run.py``.
"""

import json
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
    [None, ImportError, OSError, PermissionError, ValueError],
    ids=["available", "missing-engine", "io-error", "permission-error", "invalid-workbook"],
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
        assert captured[
            "prev_summary_df"
        ].empty, "unavailable summary must not invent prior metrics"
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
    # Relative output paths in a saved manifest are resolved from the manifest directory.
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


# ---------------------------------------------------------------------------
# Cross-directory regression: the manifest's artifact path, not cli_args.output
# resolved from the current directory, names the previous workbook.
# ---------------------------------------------------------------------------

_PRIOR_TE = 0.02
_DECOY_TE = 0.99
_CURRENT_TE = 0.05


def _summary_frame(te: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Agent": ["Base"],
            "terminal_AnnReturn": [0.06],
            "monthly_AnnVol": [0.11],
            "terminal_ShortfallProb": [0.08],
            "monthly_TE": [te],
        }
    )


def _write_nested_prior_run(tmp_path, monkeypatch):
    """Write a prior run under ``cli_workspace/runs/prior`` via ManifestWriter.

    Mirrors the CLI writers: ``cli_args.output`` keeps the original relative
    argument, ``artifact_paths.output`` is stored manifest-relative. Afterwards
    the working directory moves to ``other_workspace`` where a decoy workbook
    (TE 0.99) sits at the original ``cli_args.output`` path.
    """

    from pa_core.manifest import ManifestWriter

    cli_cwd = tmp_path / "cli_workspace"
    run_dir = cli_cwd / "runs" / "prior"
    run_dir.mkdir(parents=True)
    _summary_frame(_PRIOR_TE).to_excel(run_dir / "Outputs.xlsx", sheet_name="Summary", index=False)
    prior_cfg = cli_cwd / "prior_cfg.yaml"
    prior_cfg.write_text(yaml.safe_dump({"N_SIMULATIONS": 1}))

    monkeypatch.chdir(cli_cwd)
    ManifestWriter(Path("runs/prior/manifest.json")).write(
        config_path=prior_cfg,
        data_files=[],
        seed=7,
        cli_args={"output": "runs/prior/Outputs.xlsx"},
        artifact_paths={"output": "runs/prior/Outputs.xlsx"},
    )
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["cli_args"]["output"] == "runs/prior/Outputs.xlsx"
    assert manifest["artifact_paths"] == {"output": "Outputs.xlsx"}

    other_cwd = tmp_path / "other_workspace"
    decoy = other_cwd / "runs" / "prior" / "Outputs.xlsx"
    decoy.parent.mkdir(parents=True)
    _summary_frame(_DECOY_TE).to_excel(decoy, sheet_name="Summary", index=False)
    monkeypatch.chdir(other_cwd)
    assert Path(manifest["cli_args"]["output"]).resolve() == decoy.resolve()
    return manifest_path, manifest


def _capture_console_and_packet_diffs(monkeypatch, tmp_path):
    """Capture the console run diff and the packet's metric diff."""

    from pa_core.reporting.run_diff import build_run_diff, should_build_run_diff

    console: dict[str, pd.DataFrame] = {}
    packet: dict[str, object] = {}

    def _capture_print_run_diff(cfg_diff, metric_diff):
        console["metric_diff"] = metric_diff

    def _stub_create_export_packet(**kwargs):
        packet.update(kwargs)
        # Same computation create_export_packet performs for its appendix.
        if should_build_run_diff(kwargs.get("prev_manifest"), kwargs.get("prev_summary_df")):
            _cfg, metric_diff = build_run_diff(
                kwargs.get("manifest"),
                kwargs.get("prev_manifest"),
                kwargs["summary_df"],
                kwargs.get("prev_summary_df", pd.DataFrame()),
            )
            packet["metric_diff"] = metric_diff
        return (str(tmp_path / "out.pptx"), str(tmp_path / "out.xlsx"))

    monkeypatch.setattr("pa_core.reporting.console.print_run_diff", _capture_print_run_diff)
    monkeypatch.setattr(
        "pa_core.reporting.export_packet.create_export_packet",
        _stub_create_export_packet,
    )
    return console, packet


def _previous_te(metric_diff: pd.DataFrame) -> float:
    rows = metric_diff[metric_diff["Metric"] == "monthly_TE"]
    assert len(rows) == 1, metric_diff
    return float(rows["Previous"].iloc[0])


def _assert_prior_metrics(console, packet, manifest_path):
    pd.testing.assert_frame_equal(
        packet["prev_summary_df"],
        _summary_frame(_PRIOR_TE),
    )
    assert _previous_te(console["metric_diff"]) == pytest.approx(_PRIOR_TE)
    assert _previous_te(packet["metric_diff"]) == pytest.approx(_PRIOR_TE)
    assert _previous_te(packet["metric_diff"]) != pytest.approx(_DECOY_TE)

    # Results (compare_runs.load_prior_summary) reads the same prior Summary.
    from pa_core.llm.compare_runs import load_prior_summary

    results_summary, results_path = load_prior_summary(
        json.loads(manifest_path.read_text()), manifest_path=manifest_path
    )
    assert results_path == manifest_path.parent / "Outputs.xlsx"
    pd.testing.assert_frame_equal(results_summary, packet["prev_summary_df"])


def test_sweep_prev_diff_uses_manifest_artifact_not_cwd_decoy(monkeypatch, tmp_path):
    manifest_path, _manifest = _write_nested_prior_run(tmp_path, monkeypatch)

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

    captured: dict[str, object] = {}
    _stub_sweep_packet_cli(monkeypatch, tmp_path, captured)
    monkeypatch.setattr(
        "pa_core.sweep.run_parameter_sweep",
        lambda *_a, **_k: [
            {
                "summary": _summary_frame(_CURRENT_TE),
                "combination_id": 1,
            }
        ],
    )
    # Keep the consolidated current summary agent-only so it can diff against the
    # single-run prior while this test exercises manifest-relative prior loading.
    monkeypatch.setattr(
        "pa_core.reporting.sweep_excel.consolidate_sweep_summary",
        lambda _results: _summary_frame(_CURRENT_TE),
    )
    console, packet = _capture_console_and_packet_diffs(monkeypatch, tmp_path)

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    main(
        [
            "--config",
            str(config_path),
            "--index",
            str(idx_csv),
            "--output",
            str(tmp_path / "current" / "sweep.xlsx"),
            "--prev-manifest",
            str(manifest_path),
            "--packet",
        ]
    )

    _assert_prior_metrics(console, packet, manifest_path)


def test_single_run_prev_diff_uses_manifest_artifact_not_cwd_decoy(monkeypatch, tmp_path):
    manifest_path, _manifest = _write_nested_prior_run(tmp_path, monkeypatch)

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
    monkeypatch.setattr("pa_core.agents.registry.build_from_config", lambda _cfg: object())
    monkeypatch.setattr("pa_core.reporting.export_to_excel", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "pa_core.sim.draw_financing_series",
        lambda *_args, **_kwargs: (np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2))),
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
    monkeypatch.setattr(
        "pa_core.sim.metrics.summary_table",
        lambda _returns_map, *, benchmark=None: _summary_frame(_CURRENT_TE),
    )
    console, packet = _capture_console_and_packet_diffs(monkeypatch, tmp_path)

    repo_root = Path(__file__).resolve().parents[1]
    idx_csv = repo_root / "data" / "sp500tr_fred_divyield.csv"
    main(
        [
            "--config",
            str(config_path),
            "--index",
            str(idx_csv),
            "--output",
            str(tmp_path / "current" / "out.xlsx"),
            "--prev-manifest",
            str(manifest_path),
            "--packet",
        ]
    )

    _assert_prior_metrics(console, packet, manifest_path)
