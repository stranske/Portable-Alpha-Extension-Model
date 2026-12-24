"""CLI honors YAML ``analysis_mode`` when ``--mode`` is omitted (issue #2636)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from pa_core.cli import main
from pa_core.config import load_config
from pa_core.facade import RunArtifacts, RunOptions, apply_run_options
from pa_core.sweep import _estimate_total_combinations


def _repo_index_csv() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"


def _minimal_broadcast_payload(*, analysis_mode: str) -> dict[str, Any]:
    return {
        "N_SIMULATIONS": 1,
        "N_MONTHS": 1,
        "financing_mode": "broadcast",
        "analysis_mode": analysis_mode,
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
    }


def _fake_single_run_artifacts(cfg: object) -> RunArtifacts:
    dates = pd.date_range("2020-01-31", periods=1, freq="ME")
    series = pd.Series([0.01], index=dates)
    series.attrs["frequency"] = "monthly"
    summary = pd.DataFrame({"Agent": ["Base"], "terminal_ShortfallProb": [0.0]})
    returns = {"Base": np.array([[0.01]])}
    raw_returns = {"Base": pd.DataFrame({"returns": [0.01]})}
    return RunArtifacts(
        config=cfg,  # type: ignore[arg-type]
        index_series=series,
        returns=returns,
        summary=summary,
        inputs={},
        raw_returns=raw_returns,
        manifest={},
    )


@pytest.mark.parametrize("analysis_mode", ["capital", "single_with_sensitivity"])
def test_run_honors_yaml_analysis_mode_without_cli_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    analysis_mode: str,
) -> None:
    """YAML ``analysis_mode`` drives routing unless the user passes ``--mode``."""
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(_minimal_broadcast_payload(analysis_mode=analysis_mode)))
    out_path = tmp_path / "out.xlsx"

    sweep_calls: list[object] = []
    single_calls: list[object] = []

    def _capture_sweep(cfg: object, *_args: object, **_kwargs: object) -> list[dict[str, object]]:
        sweep_calls.append(cfg)
        combo_count = _estimate_total_combinations(cfg)  # type: ignore[arg-type]
        return [
            {
                "combination_id": idx,
                "parameters": {},
                "summary": pd.DataFrame(
                    {
                        "Agent": ["Base"],
                        "terminal_ShortfallProb": [0.0],
                        "terminal_AnnReturn": [0.0],
                    }
                ),
            }
            for idx in range(combo_count)
        ]

    def _capture_single(cfg: object, *_args: object, **_kwargs: object) -> RunArtifacts:
        single_calls.append(cfg)
        return _fake_single_run_artifacts(cfg)

    monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", _capture_sweep)
    monkeypatch.setattr("pa_core.facade.run_single", _capture_single)
    monkeypatch.setattr("pa_core.reporting.export_to_excel", lambda *_a, **_k: None)
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_a, **_k: None)
    monkeypatch.setattr(
        "pa_core.reporting.attribution.compute_sleeve_return_attribution",
        lambda *_a, **_k: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "pa_core.reporting.attribution.compute_sleeve_return_contribution",
        lambda *_a, **_k: pd.DataFrame(),
    )
    monkeypatch.setattr(
        "pa_core.reporting.attribution.compute_sleeve_cvar_contribution",
        lambda *_a, **_k: pd.DataFrame(),
    )
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(_repo_index_csv()),
            "--output",
            str(out_path),
            "--seed",
            "1",
        ]
    )

    expected = load_config(str(cfg_path))

    if analysis_mode == "capital":
        assert not single_calls
        assert len(sweep_calls) == 1
        sweep_cfg = sweep_calls[0]
        assert getattr(sweep_cfg, "analysis_mode") == "capital"
        combo_count = _estimate_total_combinations(sweep_cfg)  # type: ignore[arg-type]
        returns_combo_count = _estimate_total_combinations(
            expected.model_copy(update={"analysis_mode": "returns"})
        )
        assert combo_count == _estimate_total_combinations(expected)
        assert returns_combo_count == 81
        assert combo_count != returns_combo_count

        import openpyxl

        wb = openpyxl.load_workbook(out_path)
        combination_sheets = [
            name for name in wb.sheetnames if name not in {"Metadata", "Summary", "SummaryStats"}
        ]
        assert len(combination_sheets) == combo_count
    else:
        assert not sweep_calls
        assert len(single_calls) == 1
        assert getattr(single_calls[0], "analysis_mode") == "single_with_sensitivity"


def test_apply_run_options_preserves_yaml_analysis_mode_without_override(
    tmp_path: Path,
) -> None:
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(_minimal_broadcast_payload(analysis_mode="capital")))
    cfg = load_config(str(cfg_path))

    without_override = apply_run_options(cfg, RunOptions(seed=1))
    with_override = apply_run_options(cfg, RunOptions(analysis_mode="returns"))

    assert without_override.analysis_mode == "capital"
    assert without_override is cfg
    assert with_override.analysis_mode == "returns"


def test_run_cli_mode_overrides_yaml_analysis_mode_to_returns_sweep(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Explicit ``--mode`` replaces config and forces the parameter-sweep route."""
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(_minimal_broadcast_payload(analysis_mode="capital")))
    out_path = tmp_path / "out.xlsx"

    sweep_calls: list[object] = []
    single_calls: list[object] = []

    def _capture_sweep(cfg: object, *_args: object, **_kwargs: object) -> list[dict[str, object]]:
        sweep_calls.append(cfg)
        combo_count = _estimate_total_combinations(cfg)  # type: ignore[arg-type]
        return [
            {
                "combination_id": idx,
                "parameters": {},
                "summary": pd.DataFrame(
                    {
                        "Agent": ["Base"],
                        "terminal_ShortfallProb": [0.0],
                        "terminal_AnnReturn": [0.0],
                    }
                ),
            }
            for idx in range(combo_count)
        ]

    def _capture_single(cfg: object, *_args: object, **_kwargs: object) -> RunArtifacts:
        single_calls.append(cfg)
        return _fake_single_run_artifacts(cfg)

    monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", _capture_sweep)
    monkeypatch.setattr("pa_core.facade.run_single", _capture_single)
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_a, **_k: None)

    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(_repo_index_csv()),
            "--output",
            str(out_path),
            "--seed",
            "1",
            "--mode",
            "returns",
        ]
    )

    assert not single_calls
    assert len(sweep_calls) == 1
    sweep_cfg = sweep_calls[0]
    assert getattr(sweep_cfg, "analysis_mode") == "returns"
    combo_count = _estimate_total_combinations(sweep_cfg)  # type: ignore[arg-type]
    assert combo_count == 81

    import openpyxl

    wb = openpyxl.load_workbook(out_path)
    combination_sheets = [
        name for name in wb.sheetnames if name not in {"Metadata", "Summary", "SummaryStats"}
    ]
    assert len(combination_sheets) == combo_count
