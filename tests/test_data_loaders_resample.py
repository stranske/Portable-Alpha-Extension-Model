"""Zero-filled month reporting for ``resample_to_monthly`` and the CLI gate."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pa_core.data.loaders import load_index_returns, resample_to_monthly

yaml: Any = pytest.importorskip("yaml")

sys.modules.setdefault("streamlit", types.ModuleType("streamlit"))
pptx_mod = types.ModuleType("pptx")
pptx_util = types.ModuleType("pptx.util")
pptx_mod.Presentation = object  # type: ignore[attr-defined]
pptx_util.Inches = lambda x: x  # type: ignore[attr-defined]
pptx_mod.util = pptx_util  # type: ignore[attr-defined]
sys.modules.setdefault("pptx", pptx_mod)
sys.modules.setdefault("pptx.util", pptx_util)

from pa_core.cli import main  # noqa: E402


def _write_csv(path: Path, dates: list[str], values: list[str]) -> Path:
    rows = "\n".join(f"{d},{v}" for d, v in zip(dates, values))
    path.write_text(f"Date,Monthly_TR\n{rows}\n")
    return path


def _sparse_weekly_csv(path: Path) -> Path:
    # Weekly observations for Jan, Feb and Apr-Jun 2024; March is missing entirely.
    weeks = pd.date_range("2024-01-05", "2024-06-28", freq="W-FRI")
    weeks = weeks[weeks.month != 3]
    return _write_csv(path, [d.strftime("%Y-%m-%d") for d in weeks], ["0.001"] * len(weeks))


def _irregular_daily_csv(path: Path) -> Path:
    # Irregular business-day observations; every May value is non-numeric (dropped
    # as NaN by the loader) and July has no rows at all.
    dates = [
        "2023-04-03",
        "2023-04-17",
        "2023-05-02",
        "2023-05-19",
        "2023-06-05",
        "2023-06-06",
        "2023-06-30",
        "2023-08-14",
    ]
    values = ["0.002", "0.003", "#N/A", "n/a", "0.001", "-0.002", "0.004", "0.001"]
    return _write_csv(path, dates, values)


def test_resample_reports_zero_filled_months(tmp_path: Path) -> None:
    sparse = load_index_returns(_sparse_weekly_csv(tmp_path / "sparse.csv"))
    assert sparse.attrs["frequency"] != "monthly"
    sparse_monthly = resample_to_monthly(sparse)
    sparse_report = sparse_monthly.attrs["data_quality"]["resample"]
    assert sparse_report["zero_filled_months"] == ["2024-03"]
    assert sparse_report["zero_filled_month_count"] == 1
    assert sparse_report["output_months"] == 6
    assert sparse_monthly.loc["2024-03-31"] == 0.0
    # Loader-level quality fields survive the resample.
    assert sparse_monthly.attrs["data_quality"]["rows_in"] == len(sparse)

    irregular = load_index_returns(_irregular_daily_csv(tmp_path / "irregular.csv"))
    assert irregular.attrs["frequency"] == "irregular"
    irregular_monthly = resample_to_monthly(irregular)
    irregular_report = irregular_monthly.attrs["data_quality"]["resample"]
    assert irregular_report["zero_filled_months"] == ["2023-05", "2023-07"]
    assert irregular_report["zero_filled_month_count"] == 2
    assert irregular_report["from_frequency"] == "irregular"
    assert irregular_monthly.attrs["data_quality"]["rows_dropped"] == 2


def test_resample_separates_dropped_nans_from_zero_filled_months() -> None:
    idx = pd.to_datetime(["2024-01-05", "2024-01-12", "2024-02-02", "2024-02-09", "2024-04-05"])
    series = pd.Series([0.01, np.nan, np.nan, np.nan, 0.02], index=idx)
    series.attrs["frequency"] = "weekly"

    report = resample_to_monthly(series).attrs["data_quality"]["resample"]

    assert report["nan_observations_dropped"] == 3
    # January keeps a valid observation; February (all NaN) and March (no rows) are filled.
    assert report["zero_filled_months"] == ["2024-02", "2024-03"]


def test_resample_without_gaps_reports_none() -> None:
    idx = pd.date_range("2024-01-01", "2024-03-31", freq="D")
    series = pd.Series(0.0001, index=idx)
    series.attrs["frequency"] = "daily"

    report = resample_to_monthly(series).attrs["data_quality"]["resample"]

    assert report["zero_filled_months"] == []
    assert report["zero_filled_month_count"] == 0
    assert report["nan_observations_dropped"] == 0


@pytest.fixture
def fast_parameter_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", lambda *_a, **_k: [])
    monkeypatch.setattr(
        "pa_core.reporting.sweep_excel.export_sweep_results", lambda *_a, **_k: None
    )


def _cli_args(tmp_path: Path, index_csv: Path, *extra: str) -> list[str]:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"N_SIMULATIONS": 1, "N_MONTHS": 1, "financing_mode": "broadcast"})
    )
    return [
        "--config",
        str(cfg_path),
        "--index",
        str(index_csv),
        "--resample",
        "monthly",
        "--output",
        str(tmp_path / "out.xlsx"),
        "--seed",
        "123",
        *extra,
    ]


def test_cli_fails_on_zero_filled_months_by_default(
    tmp_path: Path, fast_parameter_sweep: None
) -> None:
    index_csv = _sparse_weekly_csv(tmp_path / "sparse.csv")

    with pytest.raises(SystemExit) as exc_info:
        main(_cli_args(tmp_path, index_csv))

    message = str(exc_info.value)
    assert "2024-03" in message
    assert "--allow-zero-filled-months" in message
    assert not (tmp_path / "manifest.json").exists()


def test_cli_allows_zero_filled_months_when_requested(
    tmp_path: Path, fast_parameter_sweep: None, capsys: pytest.CaptureFixture[str]
) -> None:
    index_csv = _irregular_daily_csv(tmp_path / "irregular.csv")

    main(_cli_args(tmp_path, index_csv, "--allow-zero-filled-months"))

    stderr = capsys.readouterr().err
    assert "Zero-filled index months" in stderr
    assert "2023-05, 2023-07" in stderr

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["data_quality"]["resample"]["zero_filled_months"] == ["2023-05", "2023-07"]
    record = json.loads((tmp_path / "run.json").read_text())
    messages = [str(w.get("message", "")) for w in record["warnings"]]
    assert any("2023-05, 2023-07" in m for m in messages), messages
