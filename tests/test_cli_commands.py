from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from expected_cli_outputs import EMPTY_STDERR, MAIN_BACKEND_STDOUT

import pa_core.__main__ as pa_module
import pa_core.pa as pa_entry
from pa_core.facade import RunArtifacts


@dataclass
class DummyConfig:
    analysis_mode: str = "single_with_sensitivity"
    N_SIMULATIONS: int = 1
    financing_mode: str = "broadcast"
    internal_financing_sigma_month: float = 0.0
    internal_pa_financing_sigma_month: float = 0.0
    ext_pa_financing_sigma_month: float = 0.0
    act_ext_financing_sigma_month: float = 0.0

    def model_dump(self) -> dict[str, Any]:
        return {"analysis_mode": self.analysis_mode}


def _make_index_series() -> pd.Series:
    dates = pd.date_range("2020-01-31", periods=2, freq="ME")
    series = pd.Series([0.01, 0.02], index=dates)
    series.attrs["frequency"] = "monthly"
    return series


def _fake_run_artifacts(cfg: DummyConfig) -> RunArtifacts:
    summary = pd.DataFrame({"Agent": ["Base"]})
    returns = {"Base": np.array([[0.01, 0.02]])}
    raw_returns = {"Base": pd.DataFrame({"returns": [0.01, 0.02]})}
    return RunArtifacts(
        config=cfg,
        index_series=_make_index_series(),
        returns=returns,
        summary=summary,
        inputs={},
        raw_returns=raw_returns,
        manifest={},
    )


def _exit_code(call: Callable[[], None]) -> int:
    try:
        call()
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else 0
    return 0


def _patch_cli_run(monkeypatch, cfg: DummyConfig) -> None:
    monkeypatch.setattr("pa_core.config.load_config", lambda *_: cfg)
    monkeypatch.setattr("pa_core.facade.apply_run_options", lambda *_: cfg)
    monkeypatch.setattr("pa_core.backend.resolve_and_set_backend", lambda *_: "numpy")
    monkeypatch.setattr("pa_core.data.load_index_returns", lambda *_: _make_index_series())
    monkeypatch.setattr("pa_core.units.normalize_index_series", lambda series, *_: series)
    monkeypatch.setattr("pa_core.facade.run_single", lambda *_: _fake_run_artifacts(cfg))
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_: None)
    monkeypatch.setattr("pa_core.reporting.export_to_excel", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "pa_core.reporting.attribution.compute_sleeve_return_attribution",
        lambda *_: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "pa_core.reporting.attribution.compute_sleeve_return_contribution",
        lambda *_: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "pa_core.reporting.attribution.compute_sleeve_cvar_contribution",
        lambda *_: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "pa_core.reporting.attribution.compute_sleeve_risk_attribution",
        lambda *_: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "pa_core.reporting.constraints.build_constraint_report", lambda *_: pd.DataFrame()
    )
    monkeypatch.setattr("pa_core.reporting.console.print_constraint_report", lambda *_: None)


def test_pa_run_command_outputs_and_exit_code(monkeypatch, tmp_path, capsys) -> None:
    cfg = DummyConfig()
    _patch_cli_run(monkeypatch, cfg)

    out_path = tmp_path / "out.xlsx"
    exit_code = _exit_code(
        lambda: pa_entry.main(
            [
                "run",
                "--config",
                "cfg.yaml",
                "--index",
                "idx.csv",
                "--output",
                str(out_path),
            ]
        )
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == MAIN_BACKEND_STDOUT
    assert captured.err == EMPTY_STDERR


def test_pa_run_warns_after_stress_preset_adds_financing_vol(monkeypatch, tmp_path, capsys) -> None:
    cfg = DummyConfig(N_SIMULATIONS=100, financing_mode="broadcast")
    stressed_cfg = DummyConfig(
        N_SIMULATIONS=100,
        financing_mode="broadcast",
        internal_financing_sigma_month=0.05,
    )
    _patch_cli_run(monkeypatch, cfg)
    monkeypatch.setattr("pa_core.stress.apply_stress_preset", lambda *_: stressed_cfg)

    out_path = tmp_path / "out.xlsx"
    exit_code = _exit_code(
        lambda: pa_entry.main(
            [
                "run",
                "--config",
                "cfg.yaml",
                "--index",
                "idx.csv",
                "--output",
                str(out_path),
                "--stress-preset",
                "liquidity_squeeze",
            ]
        )
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "financing_mode='broadcast'" in captured.out
    assert "per_path" in captured.out
    assert captured.err == EMPTY_STDERR


def test_pa_run_compare_viz_exports_html(monkeypatch, tmp_path) -> None:
    cfg = DummyConfig()
    _patch_cli_run(monkeypatch, cfg)

    captured: dict[str, bool] = {}

    def fake_compare_scenarios(_results, *, include_returns=True):
        captured["include_returns"] = include_returns
        return {"risk_return": go.Figure()}

    monkeypatch.setattr("pa_core.viz.compare_scenarios", fake_compare_scenarios)

    out_path = tmp_path / "out.xlsx"
    exit_code = _exit_code(
        lambda: pa_entry.main(
            [
                "run",
                "--config",
                "cfg.yaml",
                "--index",
                "idx.csv",
                "--output",
                str(out_path),
                "--compare-viz",
            ]
        )
    )

    assert exit_code == 0
    assert captured["include_returns"] is True
    viz_dir = tmp_path / "out_viz"
    assert (viz_dir / "risk_return.html").exists()


def test_pa_sweep_command_exports_results(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}

    class DummySweepRunner:
        def __init__(self, cfg, idx_series, seed=None, legacy_agent_rng=False) -> None:
            captured["cfg"] = cfg
            captured["idx_series"] = idx_series
            captured["seed"] = seed
            self.substream_ids = {"internal": "a", "external_pa": "b", "active_ext": "c"}

        def run(self) -> list[dict[str, object]]:
            return [
                {
                    "combination_id": 0,
                    "parameters": {},
                    "summary": pd.DataFrame({"Agent": ["Base"]}),
                }
            ]

    def fake_export(results, filename, metadata=None) -> None:
        captured["results"] = results
        captured["filename"] = filename
        captured["metadata"] = metadata

    monkeypatch.setattr("pa_core.sweep.SweepRunner", DummySweepRunner)
    monkeypatch.setattr("pa_core.data.load_index_returns", lambda *_: _make_index_series())
    monkeypatch.setattr("pa_core.units.normalize_index_series", lambda series, *_: series)
    monkeypatch.setattr("pa_core.backend.resolve_and_set_backend", lambda *_: "numpy")
    monkeypatch.setattr("pa_core.backend.get_backend", lambda: "numpy")
    monkeypatch.setattr("pa_core.reporting.sweep_excel.export_sweep_results", fake_export)

    out_path = tmp_path / "sweep.xlsx"
    exit_code = _exit_code(
        lambda: pa_entry.main(
            [
                "sweep",
                "--config",
                "examples/scenarios/my_first_scenario.yml",
                "--index",
                "idx.csv",
                "--output",
                str(out_path),
                "--seed",
                "123",
            ]
        )
    )

    assert exit_code == 0
    assert captured["filename"] == str(out_path)
    assert captured["metadata"]["rng_seed"] == 123


def test_help_lists_attribution_only_if_supported() -> None:
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root)}
    completed = subprocess.run(
        [sys.executable, "-m", "pa_core.pa", "run", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    run_help = completed.stdout
    run_has_attribution = "--attribution" in run_help

    for path in (root / "README.md", root / "docs" / "UserGuide.md"):
        doc_mentions_attribution = "--attribution" in path.read_text(encoding="utf-8")
        if doc_mentions_attribution:
            assert (
                run_has_attribution
            ), f"{path.name} documents --attribution but pa run --help does not"


def test_module_command_outputs_and_exit_code(monkeypatch, capsys) -> None:
    def fake_load_config(_: str) -> DummyConfig:
        return DummyConfig()

    def fake_run_single(*_args: Any, **_kwargs: Any) -> object:
        return object()

    def fake_export(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(pa_module, "load_config", fake_load_config)
    monkeypatch.setattr(pa_module, "load_index_returns", lambda *_: _make_index_series())
    monkeypatch.setattr(pa_module, "normalize_index_series", lambda series, *_: series)
    monkeypatch.setattr(
        pa_module, "select_vol_regime_sigma", lambda *_args, **_kwargs: (0.0, 0.0, 0.0)
    )
    monkeypatch.setattr(pa_module, "run_single", fake_run_single)
    monkeypatch.setattr(pa_module, "export", fake_export)
    monkeypatch.setattr(pa_module, "get_backend", lambda: "numpy")

    exit_code = _exit_code(
        lambda: pa_module.main(
            [
                "--config",
                "config.yaml",
                "--index",
                "index.csv",
                "--output",
                "out.xlsx",
            ]
        )
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.out == MAIN_BACKEND_STDOUT
    assert captured.err == EMPTY_STDERR
