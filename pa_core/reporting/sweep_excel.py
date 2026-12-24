from __future__ import annotations

import io
import json
import os
from typing import Any, Iterable, Mapping, Sequence

import openpyxl
import pandas as pd
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils import get_column_letter

from ..contracts import (
    SUMMARY_COMBINATION_COLUMN,
    SUMMARY_CVAR_CI95_HIGH_COLUMN,
    SUMMARY_CVAR_CI95_LOW_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_CVAR_SE_COLUMN,
    SUMMARY_CVAR_TERMINAL_COLUMN,
    SUMMARY_REQUIRED_COLUMNS,
    SUMMARY_TERMINAL_CVAR_CI95_HIGH_COLUMN,
    SUMMARY_TERMINAL_CVAR_CI95_LOW_COLUMN,
    SUMMARY_TERMINAL_CVAR_HALF_SAMPLE_DELTA_COLUMN,
    SUMMARY_TERMINAL_CVAR_SE_COLUMN,
    sweep_combination_label,
)
from ..sweep import aggregate_sweep_results
from ..types import SweepResult
from ..viz import risk_return, theme
from ..viz.export_backend import figure_to_png_bytes, run_with_browser_png_cache
from .excel import normalize_summary_columns

__all__ = [
    "SUMMARY_COMBINATION_COLUMN",
    "consolidate_sweep_summary",
    "export_sweep_results",
    "export_sweep_results_async",
    "sweep_combination_label",
    "sweep_summary_frame",
]

_SUMMARY_COLUMNS = [*SUMMARY_REQUIRED_COLUMNS, SUMMARY_COMBINATION_COLUMN]


def _attach_sweep_parameters(
    summary: pd.DataFrame, parameters: Mapping[str, Any] | None
) -> pd.DataFrame:
    """Add swept parameter values as columns, matching ``sweep_results_to_dataframe``."""
    for key, val in (parameters or {}).items():
        summary[key] = val
    return summary


def sweep_summary_frame(res: SweepResult) -> pd.DataFrame | None:
    """Normalize a sweep result summary with parameters and combination label."""
    summary_obj = res["summary"]
    if not isinstance(summary_obj, pd.DataFrame):
        return None
    summary = normalize_summary_columns(summary_obj.copy())
    _attach_sweep_parameters(summary, res.get("parameters"))
    summary["terminal_ShortfallProb"] = summary.get(
        "terminal_ShortfallProb", theme.DEFAULT_SHORTFALL_PROB
    )
    summary[SUMMARY_COMBINATION_COLUMN] = sweep_combination_label(res["combination_id"])
    return summary


def consolidate_sweep_summary(results: Sequence[SweepResult]) -> pd.DataFrame:
    """Build a combined Summary DataFrame with swept parameter columns."""
    summary_frames: list[pd.DataFrame] = []
    for res in results:
        summary = sweep_summary_frame(res)
        if summary is not None:
            summary_frames.append(summary)
    if summary_frames:
        return pd.concat(summary_frames, ignore_index=True)
    return pd.DataFrame(columns=_SUMMARY_COLUMNS)


def export_sweep_results(
    results: Iterable[SweepResult],
    filename: str = "Sweep.xlsx",
    *,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Write sweep results to an Excel workbook with one sheet per combination."""
    all_summary: pd.DataFrame | None = None
    results_list = list(results)
    meta_dict: dict[str, Any] = dict(metadata) if metadata else {}
    param_keys = sorted({key for res in results_list for key in res.get("parameters", {})})
    if param_keys:
        meta_dict["sweep_parameter_keys"] = param_keys

    with pd.ExcelWriter(filename, engine="openpyxl") as writer:
        if meta_dict:
            meta_df = pd.DataFrame(
                {
                    "Key": list(meta_dict.keys()),
                    "Value": [_serialize_metadata_value(v) for v in meta_dict.values()],
                }
            )
            meta_df.to_excel(writer, sheet_name="Metadata", index=False)
        for res in results_list:
            sheet = sweep_combination_label(res["combination_id"])
            summary = sweep_summary_frame(res)
            if summary is None:
                continue
            per_run = summary.drop(columns=[SUMMARY_COMBINATION_COLUMN], errors="ignore")
            per_run.to_excel(writer, sheet_name=sheet, index=False)

        combined = consolidate_sweep_summary(results_list)
        combined.to_excel(writer, sheet_name="Summary", index=False)
        all_summary = combined

        stats_df = aggregate_sweep_results(results_list)
        stats_df.to_excel(writer, sheet_name="SummaryStats", index=False)

    wb = openpyxl.load_workbook(filename)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for column_cells in ws.columns:
            max_len = max(
                len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells
            )
            col_idx = column_cells[0].column
            if col_idx is not None:  # Type guard for mypy/pyright
                ws.column_dimensions[get_column_letter(col_idx)].width = max_len + 2

    if (
        "Summary" in wb.sheetnames
        and all_summary is not None
        and not all_summary.empty
        and not (os.environ.get("CI") or os.environ.get("PYTEST_CURRENT_TEST"))
    ):
        ws = wb["Summary"]
        metrics = {
            "terminal_AnnReturn",
            "terminal_AnnReturn_P50",
            "terminal_AnnReturn_P10",
            "terminal_AnnReturn_P90",
            "monthly_AnnVol",
            "monthly_VaR",
            SUMMARY_CVAR_COLUMN,
            SUMMARY_CVAR_SE_COLUMN,
            SUMMARY_CVAR_CI95_LOW_COLUMN,
            SUMMARY_CVAR_CI95_HIGH_COLUMN,
            SUMMARY_CVAR_TERMINAL_COLUMN,
            SUMMARY_TERMINAL_CVAR_SE_COLUMN,
            SUMMARY_TERMINAL_CVAR_CI95_LOW_COLUMN,
            SUMMARY_TERMINAL_CVAR_CI95_HIGH_COLUMN,
            SUMMARY_TERMINAL_CVAR_HALF_SAMPLE_DELTA_COLUMN,
            "monthly_BreachProb",
            "monthly_TE",
            "monthly_TE_PerPath",
        }
        header = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
        for idx, col_name in enumerate(header, 1):
            if col_name in metrics:
                col_letter = get_column_letter(idx)
                for cell in ws[col_letter][1:]:
                    cell.number_format = "0.00%"

        try:
            fig = risk_return.make(all_summary)
            img_bytes = figure_to_png_bytes(fig)
            img = XLImage(io.BytesIO(img_bytes))
            ws.add_image(img, "H2")
        except (AttributeError, ValueError, RuntimeError, OSError, MemoryError):
            pass

    wb.save(filename)


async def export_sweep_results_async(
    results: Iterable[SweepResult],
    filename: str = "Sweep.xlsx",
    *,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    results_list = list(results)
    figs: list[Any] = []
    try:
        combined = consolidate_sweep_summary(results_list)
        if not combined.empty:
            figs.append(risk_return.make(combined))
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    await run_with_browser_png_cache(
        figs,
        lambda: export_sweep_results(results_list, filename=filename, metadata=metadata),
    )


def _serialize_metadata_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value
