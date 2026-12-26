from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pa_core.reporting.sweep_excel import consolidate_sweep_summary, export_sweep_results
from pa_core.sim.metrics import summary_table
from tests.cvar_diagnostics import CVAR_DIAGNOSTIC_COLUMNS

openpyxl = pytest.importorskip("openpyxl")
pptx = pytest.importorskip("pptx")

ONE_PX_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAASsJTYQAAAAASUVORK5CYII="
)


def _presentation_text(presentation) -> str:
    texts: list[str] = []
    for slide in presentation.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
    return "\n".join(texts)


def test_export_sweep_results_writes_summary_and_run_sheet(tmp_path: Path, monkeypatch) -> None:
    from pa_core.reporting import sweep_excel

    results = [
        {
            "combination_id": 1,
            "summary": pd.DataFrame(
                {"Agent": ["Base"], "terminal_AnnReturn": [0.05], "monthly_AnnVol": [0.1]}
            ),
        }
    ]

    def _raise_make(*_args, **_kwargs):
        raise RuntimeError("no image")

    monkeypatch.setattr(sweep_excel.risk_return, "make", _raise_make)

    out_path = tmp_path / "sweep.xlsx"
    export_sweep_results(results, filename=str(out_path))

    wb = openpyxl.load_workbook(out_path)
    assert {"Run1", "Summary"} <= set(wb.sheetnames)

    for name in ["Run1", "Summary"]:
        assert wb[name].freeze_panes == "A2"

    header = [cell.value for cell in next(wb["Summary"].iter_rows(max_row=1))]
    assert "terminal_ShortfallProb" in header


def test_export_sweep_results_preserves_cvar_diagnostics(tmp_path: Path, monkeypatch) -> None:
    from pa_core.reporting import sweep_excel

    base_returns = np.linspace(-0.10, 0.08, 1200, dtype=float).reshape(200, 6)
    active_returns = np.linspace(-0.12, 0.10, 1200, dtype=float).reshape(200, 6)
    returns = {
        "Base": base_returns,
        "A": active_returns,
    }
    summary = summary_table(returns, benchmark="Base")
    results = [{"combination_id": 1, "summary": summary}]

    def _raise_make(*_args, **_kwargs):
        raise RuntimeError("no image")

    monkeypatch.setattr(sweep_excel.risk_return, "make", _raise_make)

    out_path = tmp_path / "sweep_cvar.xlsx"
    export_sweep_results(results, filename=str(out_path))

    wb = openpyxl.load_workbook(out_path, data_only=True)
    header = [cell.value for cell in next(wb["Summary"].iter_rows(max_row=1))]
    for column in CVAR_DIAGNOSTIC_COLUMNS:
        assert column in header
    first_row = next(wb["Summary"].iter_rows(min_row=2, max_row=2, values_only=True))
    row = dict(zip(header, first_row))
    for column in CVAR_DIAGNOSTIC_COLUMNS:
        assert isinstance(row[column], (int, float))


@pytest.mark.parametrize(
    "param_key,param_values",
    [
        ("mu_H", [0.01, 0.02]),
        ("external_pa_capital", [100.0, 150.0]),
    ],
)
def test_export_sweep_results_includes_parameter_columns_in_summary(
    tmp_path: Path, monkeypatch, param_key: str, param_values: list[float]
) -> None:
    from pa_core.reporting import sweep_excel

    results = [
        {
            "combination_id": idx + 1,
            "parameters": {param_key: value},
            "summary": pd.DataFrame(
                {"Agent": ["Base"], "terminal_AnnReturn": [0.05], "monthly_AnnVol": [0.1]}
            ),
        }
        for idx, value in enumerate(param_values)
    ]

    def _raise_make(*_args, **_kwargs):
        raise RuntimeError("no image")

    monkeypatch.setattr(sweep_excel.risk_return, "make", _raise_make)

    out_path = tmp_path / f"sweep_{param_key}.xlsx"
    export_sweep_results(results, filename=str(out_path))

    wb = openpyxl.load_workbook(out_path)
    header = [cell.value for cell in next(wb["Summary"].iter_rows(max_row=1))]
    assert param_key in header

    run_header = [cell.value for cell in next(wb["Run1"].iter_rows(max_row=1))]
    assert param_key in run_header
    assert "Combination" not in run_header

    rows = list(wb["Summary"].iter_rows(min_row=2, max_row=wb["Summary"].max_row, values_only=True))
    values = [dict(zip(header, row))[param_key] for row in rows]
    assert set(values) == set(param_values)

    meta_ws = wb["Metadata"]
    meta = {
        row[0].value: row[1].value
        for row in meta_ws.iter_rows(min_row=2, max_row=meta_ws.max_row, values_only=False)
        if row[0].value is not None
    }
    documented = json.loads(meta["sweep_parameter_keys"])
    assert param_key in documented


def test_consolidate_sweep_summary_includes_parameter_columns() -> None:
    results = [
        {
            "combination_id": 1,
            "parameters": {"mu_H": 0.01},
            "summary": pd.DataFrame(
                {"Agent": ["Base"], "terminal_AnnReturn": [0.05], "monthly_AnnVol": [0.1]}
            ),
        },
        {
            "combination_id": 2,
            "parameters": {"mu_H": 0.02},
            "summary": pd.DataFrame(
                {"Agent": ["Base"], "terminal_AnnReturn": [0.06], "monthly_AnnVol": [0.11]}
            ),
        },
    ]
    combined = consolidate_sweep_summary(results)
    assert "mu_H" in combined.columns
    assert "Combination" in combined.columns
    assert set(combined["mu_H"].tolist()) == {0.01, 0.02}


def test_create_export_packet_summary_includes_swept_parameters(tmp_path: Path) -> None:
    """Packet Excel and summary slides mirror consolidate_sweep_summary columns."""
    from pa_core.reporting.export_packet import create_export_packet

    results = [
        {
            "combination_id": 1,
            "parameters": {"mu_H": 0.01},
            "summary": pd.DataFrame(
                {
                    "Agent": ["Base"],
                    "terminal_AnnReturn": [0.05],
                    "monthly_AnnVol": [0.1],
                    "terminal_ShortfallProb": [0.08],
                }
            ),
        },
        {
            "combination_id": 2,
            "parameters": {"mu_H": 0.02},
            "summary": pd.DataFrame(
                {
                    "Agent": ["Base"],
                    "terminal_AnnReturn": [0.06],
                    "monthly_AnnVol": [0.11],
                    "terminal_ShortfallProb": [0.09],
                }
            ),
        },
    ]
    summary = consolidate_sweep_summary(results)

    class _Fig:
        def to_image(self, format: str = "png", engine: str = "kaleido") -> bytes:
            return ONE_PX_PNG

    pptx_path, excel_path = create_export_packet(
        figs=[_Fig()],
        summary_df=summary,
        raw_returns_dict={"Summary": summary},
        inputs_dict={},
        base_filename=tmp_path / "sweep_packet",
    )

    wb = openpyxl.load_workbook(excel_path)
    header = [cell.value for cell in next(wb["Summary"].iter_rows(max_row=1))]
    assert "mu_H" in header

    presentation = pptx.Presentation(pptx_path)
    summary_slide = presentation.slides[2]
    table = next(shape.table for shape in summary_slide.shapes if shape.has_table)
    slide_header = [table.cell(0, col).text for col in range(len(summary.columns))]
    assert "mu_H" in slide_header
    assert Path(pptx_path).exists()
    assert Path(excel_path).exists()


def test_export_sweep_results_writes_summary_when_empty(tmp_path: Path) -> None:
    out_path = tmp_path / "sweep_empty.xlsx"
    export_sweep_results([], filename=str(out_path))

    wb = openpyxl.load_workbook(out_path)
    assert "Summary" in wb.sheetnames

    header = [cell.value for cell in next(wb["Summary"].iter_rows(max_row=1))]
    assert "terminal_ShortfallProb" in header


def test_create_export_packet_writes_files_and_manifest_slide(tmp_path: Path) -> None:
    from pa_core.reporting.disclaimers import LIMITATIONS_TITLE
    from pa_core.reporting.export_packet import create_export_packet

    summary = pd.DataFrame({"Agent": ["Base"], "terminal_AnnReturn": [0.05]})
    raw_returns = {"Base": pd.DataFrame([[0.01, 0.02]], columns=[0, 1])}
    inputs = {"foo": 1}

    class _Fig:
        def to_image(self, format: str = "png", engine: str = "kaleido") -> bytes:
            return ONE_PX_PNG

    manifest = {
        "git_commit": "abc123",
        "timestamp": "2024-01-01T00:00:00Z",
        "seed": 42,
        "data_files": {"data.csv": "a" * 64},
        "cli_args": {"mode": "returns"},
        "config": {"N_SIMULATIONS": 1000, "N_MONTHS": 12},
    }

    pptx_path, excel_path = create_export_packet(
        figs=[_Fig()],
        summary_df=summary,
        raw_returns_dict=raw_returns,
        inputs_dict=inputs,
        base_filename=tmp_path / "packet",
        alt_texts=["Summary chart"],
        manifest=manifest,
    )

    assert Path(pptx_path).exists()
    assert Path(excel_path).exists()

    presentation = pptx.Presentation(pptx_path)
    assert len(presentation.slides) == 6
    assert LIMITATIONS_TITLE in _presentation_text(presentation)


def test_create_export_packet_skips_run_diff_without_prior_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pa_core.reporting.export_packet import create_export_packet

    def _unexpected_build_run_diff(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("build_run_diff must not run without prior manifest or summary")

    monkeypatch.setattr(
        "pa_core.reporting.run_diff.build_run_diff",
        _unexpected_build_run_diff,
    )

    summary = pd.DataFrame({"Agent": ["Base"], "terminal_AnnReturn": [0.05]})
    raw_returns = {"Base": pd.DataFrame([[0.01]], columns=[0])}
    inputs = {"foo": 1}

    class _Fig:
        def to_image(self, format: str = "png", engine: str = "kaleido") -> bytes:
            return ONE_PX_PNG

    pptx_path, excel_path = create_export_packet(
        figs=[_Fig()],
        summary_df=summary,
        raw_returns_dict=raw_returns,
        inputs_dict=inputs,
        base_filename=tmp_path / "first_run_packet",
        prev_summary_df=None,
        prev_manifest=None,
    )

    assert Path(pptx_path).is_file()
    assert Path(excel_path).is_file()
    with pd.ExcelFile(excel_path) as workbook:
        assert "ConfigDiff" not in workbook.sheet_names
        assert "MetricDiff" not in workbook.sheet_names


def test_create_export_packet_adds_tornado_slide(tmp_path: Path) -> None:
    from pa_core.reporting.disclaimers import LIMITATIONS_TITLE
    from pa_core.reporting.export_packet import create_export_packet

    summary = pd.DataFrame({"Agent": ["Base"], "terminal_AnnReturn": [0.05]})
    raw_returns = {"Base": pd.DataFrame([[0.01, 0.02]], columns=[0, 1])}
    sens_df = pd.DataFrame(
        {
            "Parameter": ["mu_H"],
            "Base": [0.05],
            "Minus": [0.04],
            "Plus": [0.06],
            "Low": [-0.01],
            "High": [0.01],
            "DeltaAbs": [0.01],
        }
    )
    sens_df.attrs.update({"metric": "terminal_AnnReturn", "units": "%", "tickformat": ".2%"})
    inputs = {"_sensitivity_df": sens_df}

    class _Fig:
        layout = type("Layout", (), {"title": type("Title", (), {"text": "Summary"})()})()

    pptx_path, _excel_path = create_export_packet(
        figs=[_Fig()],
        summary_df=summary,
        raw_returns_dict=raw_returns,
        inputs_dict=inputs,
        base_filename=tmp_path / "packet",
    )

    presentation = pptx.Presentation(pptx_path)
    assert len(presentation.slides) == 6
    assert LIMITATIONS_TITLE in _presentation_text(presentation)


def test_export_to_excel_includes_tornado_snapshot(tmp_path: Path) -> None:
    from pa_core.reporting.excel import export_to_excel

    summary = pd.DataFrame({"Agent": ["Base"], "terminal_AnnReturn": [0.05]})
    sens_df = pd.DataFrame(
        {
            "Parameter": ["mu_H", "sigma_H"],
            "Base": [0.05, 0.05],
            "Minus": [0.04, 0.045],
            "Plus": [0.055, 0.052],
            "Low": [-0.01, -0.005],
            "High": [0.005, 0.002],
            "DeltaAbs": [0.01, 0.005],
        }
    )
    sens_df.attrs.update({"metric": "terminal_AnnReturn", "units": "%", "tickformat": ".2%"})
    inputs = {"_sensitivity_df": sens_df}
    out_path = tmp_path / "outputs.xlsx"

    export_to_excel(inputs, summary, {}, filename=str(out_path))

    wb = openpyxl.load_workbook(out_path)
    assert "Sensitivity" in wb.sheetnames
    ws = wb["Sensitivity"]
    assert ws._images, "Expected tornado chart snapshot in Sensitivity sheet"

    # Fractional returns render as percent so deltas read as percentage points.
    header = [cell.value for cell in ws[1]]
    for col_name, expected in {
        "Base": "0.00%",
        "Minus": "0.00%",
        "Plus": "0.00%",
        "Low": "0.000%",
        "High": "0.000%",
        "DeltaAbs": "0.000%",
    }.items():
        col_idx = header.index(col_name) + 1
        cells = [ws.cell(row=r, column=col_idx) for r in range(2, ws.max_row + 1)]
        assert cells and all(c.number_format == expected for c in cells), col_name
    assert ws.cell(row=2, column=header.index("Parameter") + 1).number_format == "General"


def test_export_to_excel_includes_sunburst_snapshot(tmp_path: Path) -> None:
    from pa_core.reporting.excel import export_to_excel

    summary = pd.DataFrame({"Agent": ["Base"], "terminal_AnnReturn": [0.05]})
    attr_df = pd.DataFrame({"Agent": ["Base"], "Sub": ["Core"], "Return": [0.01]})
    risk_df = pd.DataFrame(
        {
            "Agent": ["Base"],
            "BetaVol": [0.1],
            "AlphaVol": [0.05],
            "CorrWithIndex": [0.8],
            "AnnVolApprox": [0.12],
            "TEApprox": [0.03],
        }
    )
    inputs = {"_attribution_df": attr_df, "_risk_attr_df": risk_df}
    out_path = tmp_path / "outputs.xlsx"

    export_to_excel(inputs, summary, {}, filename=str(out_path))

    wb = openpyxl.load_workbook(out_path)
    assert {"Attribution", "RiskAttribution"} <= set(wb.sheetnames)
    ws = wb["Attribution"]
    assert ws._images, "Expected sunburst chart snapshot in Attribution sheet"


def test_export_to_excel_includes_sleeve_attribution_sheet(tmp_path: Path) -> None:
    from pa_core.reporting.excel import export_to_excel

    summary = pd.DataFrame({"Agent": ["Base"], "terminal_AnnReturn": [0.05]})
    sleeve_attr = pd.DataFrame(
        {
            "Agent": ["ExternalPA", "ActiveExt", "Total"],
            "ReturnContribution": [0.12, 0.08, 0.2],
        }
    )
    inputs = {"_sleeve_attribution_df": sleeve_attr}
    out_path = tmp_path / "outputs.xlsx"

    export_to_excel(inputs, summary, {}, filename=str(out_path))

    wb = openpyxl.load_workbook(out_path)
    assert "sleeve_attribution" in wb.sheetnames


def test_export_to_excel_includes_correlation_repair_sheets(tmp_path: Path) -> None:
    from pa_core.reporting.excel import export_to_excel

    summary = pd.DataFrame({"Agent": ["Base"], "terminal_AnnReturn": [0.05]})
    corr_before = pd.DataFrame([[1.0, 0.1], [0.1, 1.0]], index=["A", "B"], columns=["A", "B"])
    corr_after = pd.DataFrame([[1.0, 0.05], [0.05, 1.0]], index=["A", "B"], columns=["A", "B"])
    corr_delta = corr_after - corr_before
    repair_info = pd.DataFrame(
        [
            {
                "mode": "auto",
                "method": "near_pd",
                "shrinkage": 0.0,
                "min_eigenvalue_before": -0.01,
                "min_eigenvalue_after": 0.0,
                "max_abs_delta": float(corr_delta.abs().to_numpy().max()),
            }
        ]
    )
    inputs = {
        "_corr_before_df": corr_before,
        "_corr_after_df": corr_after,
        "_corr_delta_df": corr_delta,
        "_corr_repair_info_df": repair_info,
    }
    out_path = tmp_path / "outputs.xlsx"

    export_to_excel(inputs, summary, {}, filename=str(out_path))

    wb = openpyxl.load_workbook(out_path)
    assert {"CorrInput", "CorrUsed", "CorrDelta", "CorrRepairInfo"} <= set(wb.sheetnames)
