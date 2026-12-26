"""First-run committee packet export without a prior manifest."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pandas as pd
import pytest
import yaml

import pa_core
from pa_core.cli import main
from pa_core.reporting.run_diff import should_build_run_diff

ONE_PX_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _install_fake_viz(monkeypatch: pytest.MonkeyPatch) -> object:
    class _Fig:
        def to_image(self, format: str = "png", engine: str = "kaleido") -> bytes:
            return ONE_PX_PNG

        def write_image(self, *_args, **_kwargs) -> None:
            return None

    figure = _Fig()
    viz = types.ModuleType("pa_core.viz")
    viz.risk_return = types.SimpleNamespace(make=lambda _df: figure)
    viz.sharpe_ladder = types.SimpleNamespace(make=lambda _df: figure)
    viz.tornado = types.SimpleNamespace(
        series_from_sensitivity=lambda _df: pd.Series(dtype=float),
        make=lambda *_a, **_k: figure,
    )
    viz.theme = types.SimpleNamespace(DEFAULT_SHORTFALL_PROB=0.1)
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz)
    monkeypatch.setattr(pa_core, "viz", viz)
    monkeypatch.setattr(
        "pa_core.sim.sensitivity.one_factor_deltas", lambda *_args, **_kwargs: pd.DataFrame()
    )
    return figure


def test_packet_without_prior_manifest_writes_pptx(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A first run with --packet must write the deck and exit successfully."""
    monkeypatch.chdir(tmp_path)
    _install_fake_viz(monkeypatch)
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_args, **_kwargs: None)

    gate_calls: list[tuple[object, object]] = []

    def _record_should_build_run_diff(previous_manifest: object, previous_summary: object) -> bool:
        gate_calls.append((previous_manifest, previous_summary))
        return should_build_run_diff(previous_manifest, previous_summary)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "pa_core.reporting.run_diff.should_build_run_diff",
        _record_should_build_run_diff,
    )

    def _unexpected_build_run_diff(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("build_run_diff must not run without a prior manifest or summary")

    monkeypatch.setattr(
        "pa_core.reporting.run_diff.build_run_diff",
        _unexpected_build_run_diff,
    )

    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "analysis_mode": "single_with_sensitivity",
            }
        )
    )
    index = Path(__file__).resolve().parents[1] / "data/sp500tr_fred_divyield.csv"
    output = tmp_path / "result.xlsx"

    exit_code = 0
    try:
        main(
            [
                "--config",
                str(config),
                "--index",
                str(index),
                "--output",
                str(output),
                "--seed",
                "123",
                "--sensitivity",
                "--packet",
            ],
            emit_deprecation_warning=False,
        )
    except SystemExit as exc:
        exit_code = exc.code if exc.code is not None else 1

    assert exit_code == 0
    pptx_path = tmp_path / "result.pptx"
    assert pptx_path.is_file()
    assert pptx_path.stat().st_size > 0
    assert gate_calls, "packet export must consult should_build_run_diff on first run"
    prev_manifest_seen, prev_summary_seen = gate_calls[0]
    assert prev_manifest_seen is None
    assert isinstance(prev_summary_seen, pd.DataFrame) and prev_summary_seen.empty

    excel_path = tmp_path / "result.xlsx"
    assert excel_path.is_file()
    with pd.ExcelFile(excel_path) as workbook:
        assert "ConfigDiff" not in workbook.sheet_names
        assert "MetricDiff" not in workbook.sheet_names


def test_first_run_packet_export_failure_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """First-run packet errors must not report success or leave a deck on disk."""
    monkeypatch.chdir(tmp_path)
    _install_fake_viz(monkeypatch)
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_args, **_kwargs: None)

    def _fail_packet(**_kwargs: object) -> tuple[Path, Path]:
        raise ValueError("packet unavailable")

    monkeypatch.setattr("pa_core.reporting.export_packet.create_export_packet", _fail_packet)

    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": 1,
                "financing_mode": "broadcast",
                "analysis_mode": "single_with_sensitivity",
            }
        )
    )
    index = Path(__file__).resolve().parents[1] / "data/sp500tr_fred_divyield.csv"
    output = tmp_path / "result.xlsx"

    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--config",
                str(config),
                "--index",
                str(index),
                "--output",
                str(output),
                "--seed",
                "123",
                "--sensitivity",
                "--packet",
            ],
            emit_deprecation_warning=False,
        )

    assert exc_info.value.code == 1
    assert "Export packet failed" in capsys.readouterr().out
    assert not (tmp_path / "result.pptx").exists(), "failed packet export must not write a deck"
