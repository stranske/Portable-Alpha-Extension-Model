from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
from types import SimpleNamespace
from typing import Any, Dict, Mapping, cast

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils import get_column_letter

from ..config import ModelConfig
from ..contracts import (
    SUMMARY_CVAR_CI95_HIGH_COLUMN,
    SUMMARY_CVAR_CI95_LOW_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_CVAR_SE_COLUMN,
    SUMMARY_CVAR_TERMINAL_COLUMN,
    SUMMARY_TERMINAL_CVAR_CI95_HIGH_COLUMN,
    SUMMARY_TERMINAL_CVAR_CI95_LOW_COLUMN,
    SUMMARY_TERMINAL_CVAR_HALF_SAMPLE_DELTA_COLUMN,
    SUMMARY_TERMINAL_CVAR_SE_COLUMN,
)
from ..sim.metrics import metric_definitions_df
from ..viz import risk_return, theme
from ..viz.export_backend import figure_to_png_bytes, run_with_browser_png_cache

__all__ = ["export_to_excel", "export_to_excel_async"]

logger = logging.getLogger(__name__)

_ONE_PX_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR4nGNgYAAAAAMAASsJTYQAAAAASUVORK5CYII="
)

_LEGACY_SUMMARY_COLUMN_MAP = {
    "AnnReturn": "terminal_AnnReturn",
    "ExcessReturn": "terminal_ExcessReturn",
    "AnnVol": "monthly_AnnVol",
    "VaR": "monthly_VaR",
    "CVaR": "monthly_CVaR",
    "TerminalCVaR": "terminal_CVaR",
    "MaxDD": "monthly_MaxDD",
    "TimeUnderWater": "monthly_TimeUnderWater",
    "BreachProb": "monthly_BreachProb",
    "BreachCount": "monthly_BreachCountPath0",
    "BreachCountPath0": "monthly_BreachCountPath0",
    "ShortfallProb": "terminal_ShortfallProb",
    "TrackingErr": "monthly_TE",
    "TE": "monthly_TE",
}


def normalize_summary_columns(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of summary columns normalized to monthly_/terminal_ prefixes."""
    if summary_df.empty:
        return summary_df
    rename: dict[str, str] = {}
    for old, new in _LEGACY_SUMMARY_COLUMN_MAP.items():
        if old in summary_df.columns and new not in summary_df.columns:
            rename[old] = new
    if not rename:
        return summary_df
    return summary_df.rename(columns=rename)


def export_to_excel(
    inputs_dict: Dict[str, Any],
    summary_df: pd.DataFrame,
    raw_returns_dict: Dict[str, Any],
    filename: str = "Outputs.xlsx",
    *,
    pivot: bool = False,
    diff_config_df: pd.DataFrame | None = None,
    diff_metrics_df: pd.DataFrame | None = None,
    metadata: Mapping[str, Any] | None = None,
    finalize: bool = True,
) -> None:
    """Write inputs, summary, and raw returns into an Excel workbook.

    Parameters
    ----------
    inputs_dict : dict
        Mapping of input parameter names to values.
    summary_df : pandas.DataFrame
        Summary metrics to write to the ``Summary`` sheet.
    raw_returns_dict : dict[str, pandas.DataFrame]
        Per-agent returns matrices.
    filename : str, optional
        Destination Excel file name. Defaults to ``"Outputs.xlsx"``.
    pivot : bool, optional
        If ``True``, collapse all raw returns into a single ``AllReturns`` sheet
        in long format (``Sim``, ``Month``, ``Agent``, ``Return``). Otherwise a
        separate sheet is written per agent. Defaults to ``False``.
    metadata : Mapping[str, Any], optional
        Optional metadata key-value pairs to include in a ``Metadata`` sheet.
    finalize : bool, optional
        If ``True``, apply formatting and embed charts after writing sheets.
        When appending extra sheets later, set to ``False`` and call
        ``finalize_excel_workbook`` after the append. Defaults to ``True``.
    """

    attr_df = _optional_df(inputs_dict, "_attribution_df")
    sleeve_attr_df = _optional_df(inputs_dict, "_sleeve_attribution_df")
    risk_df = _optional_df(inputs_dict, "_risk_attr_df")
    trade_df = _optional_df(inputs_dict, "_tradeoff_df")
    constraint_df = _optional_df(inputs_dict, "_constraint_report_df")
    agent_semantics_df = _ensure_agent_semantics_df(inputs_dict)
    corr_before_df = _optional_df(inputs_dict, "_corr_before_df")
    corr_after_df = _optional_df(inputs_dict, "_corr_after_df")
    corr_delta_df = _optional_df(inputs_dict, "_corr_delta_df")
    corr_repair_info_df = _optional_df(inputs_dict, "_corr_repair_info_df")

    with pd.ExcelWriter(filename, engine="openpyxl") as writer:
        df_inputs = pd.DataFrame(
            {
                "Parameter": list(inputs_dict.keys()),
                "Value": list(inputs_dict.values()),
            }
        )
        df_inputs.to_excel(writer, sheet_name="Inputs", index=False)
        if metadata:
            meta_df = pd.DataFrame(
                {
                    "Key": list(metadata.keys()),
                    "Value": [_serialize_metadata_value(v) for v in metadata.values()],
                }
            )
            meta_df.to_excel(writer, sheet_name="Metadata", index=False)
        summary_df = normalize_summary_columns(summary_df.copy())
        summary_df["terminal_ShortfallProb"] = summary_df.get(
            "terminal_ShortfallProb", theme.DEFAULT_SHORTFALL_PROB
        )
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        metric_definitions_df().to_excel(writer, sheet_name="MetricDefinitions", index=False)

        # Optional: Sensitivity sheet if provided
        sens_df = _optional_df(inputs_dict, "_sensitivity_df")
        if sens_df is not None and not sens_df.empty:
            # Write a concise view
            cols = [
                c
                for c in [
                    "Parameter",
                    "Base",
                    "Minus",
                    "Plus",
                    "Low",
                    "High",
                    "DeltaAbs",
                ]
                if c in sens_df.columns
            ]
            sens_df[cols].to_excel(writer, sheet_name="Sensitivity", index=False)
        # Optional diff sheets
        if diff_config_df is not None and not diff_config_df.empty:
            diff_config_df.to_excel(writer, sheet_name="ConfigDiff", index=False)
        if diff_metrics_df is not None and not diff_metrics_df.empty:
            diff_metrics_df.to_excel(writer, sheet_name="MetricDiff", index=False)

        # Optional: write Attribution sheet if provided in inputs_dict
        if attr_df is not None and not attr_df.empty:
            cols = [c for c in ["Agent", "Sub", "Return"] if c in attr_df.columns]
            if cols:
                attr_df[cols].to_excel(writer, sheet_name="Attribution", index=False)

        # Optional: write sleeve attribution sheet if provided
        if sleeve_attr_df is not None and not sleeve_attr_df.empty:
            cols = [
                c
                for c in ["Agent", "ReturnContribution", "CVaRContribution"]
                if c in sleeve_attr_df.columns
            ]
            if cols:
                sleeve_attr_df[cols].to_excel(writer, sheet_name="sleeve_attribution", index=False)

        # Optional: write RiskAttribution sheet if provided
        if risk_df is not None and not risk_df.empty:
            cols = [
                c
                for c in [
                    "Agent",
                    "BetaVol",
                    "AlphaVol",
                    "CorrWithIndex",
                    "AnnVolApprox",
                    "TEApprox",
                ]
                if c in risk_df.columns
            ]
            if cols:
                risk_df[cols].to_excel(writer, sheet_name="RiskAttribution", index=False)

        # Optional: write Sleeve Trade-offs sheet if provided in inputs_dict
        if trade_df is not None and not trade_df.empty:
            trade_df.to_excel(writer, sheet_name="SleeveTradeoffs", index=True)
        if constraint_df is not None and not constraint_df.empty:
            constraint_df.to_excel(writer, sheet_name="ConstraintBreaches", index=False)
        if agent_semantics_df is not None and not agent_semantics_df.empty:
            agent_semantics_df.to_excel(writer, sheet_name="AgentSemantics", index=False)
        if corr_before_df is not None and not corr_before_df.empty:
            corr_before_df.to_excel(writer, sheet_name="CorrInput", index=True)
        if corr_after_df is not None and not corr_after_df.empty:
            corr_after_df.to_excel(writer, sheet_name="CorrUsed", index=True)
        if corr_delta_df is not None and not corr_delta_df.empty:
            corr_delta_df.to_excel(writer, sheet_name="CorrDelta", index=True)
        if corr_repair_info_df is not None and not corr_repair_info_df.empty:
            corr_repair_info_df.to_excel(writer, sheet_name="CorrRepairInfo", index=False)

        # Write returns either pivoted or per-sheet
        if pivot:
            frames = []
            for name, df in raw_returns_dict.items():
                if isinstance(df, pd.DataFrame) and not df.empty:
                    stacked = df.stack()
                    stacked.name = "Return"
                    long_df = stacked.reset_index()
                    long_df.columns = ["Sim", "Month", "Return"]
                    long_df["Agent"] = name
                    frames.append(long_df[["Sim", "Month", "Agent", "Return"]])
            if frames:
                all_returns = pd.concat(frames, ignore_index=True)
                all_returns.to_excel(writer, sheet_name="AllReturns", index=False)
        else:
            for sheet_name, df in raw_returns_dict.items():
                if isinstance(df, pd.DataFrame):
                    safe_name = sheet_name if len(sheet_name) <= 31 else sheet_name[:31]
                    df.to_excel(writer, sheet_name=safe_name, index=True)

    if finalize:
        finalize_excel_workbook(
            filename,
            inputs_dict,
            summary_df,
        )


def _optional_df(inputs_dict: Dict[str, Any], key: str) -> pd.DataFrame | None:
    value = inputs_dict.get(key)
    return value if isinstance(value, pd.DataFrame) else None


def _coerce_agent_semantics_df(value: Any) -> pd.DataFrame | None:
    def _mapping_is_row(mapping: dict[str, Any]) -> bool:
        for item in mapping.values():
            if isinstance(item, dict):
                return False
            if pd.api.types.is_list_like(item) and not isinstance(item, (str, bytes)):
                return False
        return True

    if isinstance(value, np.ndarray):
        return _coerce_agent_semantics_df(value.tolist())
    if isinstance(value, pd.DataFrame):
        return value
    if isinstance(value, pd.Series):
        return pd.DataFrame([value])
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, pd.DataFrame) for item in value):
            return pd.concat(list(value), ignore_index=True)
        if value and all(isinstance(item, (pd.Series, dict)) for item in value):
            return pd.DataFrame(list(value))
        if value and all(isinstance(item, (pd.DataFrame, pd.Series, dict)) for item in value):
            frames = []
            for item in value:
                if isinstance(item, pd.DataFrame):
                    frames.append(item)
                else:
                    frames.append(pd.DataFrame([item]))
            return pd.concat(frames, ignore_index=True)
        try:
            return pd.DataFrame(value)
        except (ValueError, TypeError):
            logger.warning("Failed to coerce value into a DataFrame", exc_info=True)
            return None
    if isinstance(value, dict):
        if value and _mapping_is_row(value):
            return pd.DataFrame([value])
        try:
            return pd.DataFrame(value)
        except (ValueError, TypeError):
            logger.warning("Failed to coerce value into a DataFrame", exc_info=True)
            return None
    return None


def _to_builtin_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _to_builtin_scalar(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return _to_builtin_scalar(value.tolist())
    if isinstance(value, dict):
        return {key: _to_builtin_scalar(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_to_builtin_scalar(item) for item in value]
    if isinstance(value, tuple):
        return [_to_builtin_scalar(item) for item in value]
    return value


def _records_to_builtin(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{key: _to_builtin_scalar(val) for key, val in row.items()} for row in records]


def _ensure_agent_semantics_df(inputs_dict: Dict[str, Any]) -> pd.DataFrame | None:
    value = inputs_dict.get("_agent_semantics_df")
    df = _coerce_agent_semantics_df(value)
    if isinstance(df, pd.DataFrame) and not df.empty:
        if isinstance(value, (pd.DataFrame, pd.Series, dict, tuple)):
            inputs_dict["_agent_semantics_df"] = _records_to_builtin(df.to_dict(orient="records"))
        elif isinstance(value, list):
            if value:
                if all(isinstance(item, dict) for item in value):
                    inputs_dict["_agent_semantics_df"] = _records_to_builtin(list(value))
                else:
                    inputs_dict["_agent_semantics_df"] = _records_to_builtin(
                        df.to_dict(orient="records")
                    )
        return df
    agents = inputs_dict.get("agents")
    if agents is None:
        return df if isinstance(df, pd.DataFrame) else None
    total_capital = inputs_dict.get("total_fund_capital")
    try:
        from .agent_semantics import build_agent_semantics
    except ImportError:
        return df if isinstance(df, pd.DataFrame) else None
    cfg = SimpleNamespace(agents=agents)
    if total_capital is not None:
        setattr(cfg, "total_fund_capital", total_capital)
    for attr in (
        "reference_sigma",
        "volatility_multiple",
        "financing_model",
        "financing_schedule_path",
        "financing_term_months",
    ):
        if attr in inputs_dict:
            setattr(cfg, attr, inputs_dict[attr])
    df = build_agent_semantics(cast(ModelConfig, cfg))
    inputs_dict["_agent_semantics_df"] = _records_to_builtin(df.to_dict(orient="records"))
    return df


def _serialize_metadata_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, sort_keys=True)
    return value


def finalize_excel_workbook(
    filename: str, inputs_dict: Dict[str, Any], summary_df: pd.DataFrame
) -> None:
    """Apply formatting and embed charts once all sheets are written."""
    summary_df = normalize_summary_columns(summary_df.copy())
    sens_df = _optional_df(inputs_dict, "_sensitivity_df")
    attr_df = _optional_df(inputs_dict, "_attribution_df")

    wb = openpyxl.load_workbook(filename)
    if inputs_dict.get("correlation_repair_applied"):
        existing = wb.properties.keywords or ""
        tag = "correlation_repair_applied=true"
        if tag not in existing:
            wb.properties.keywords = f"{existing}; {tag}".strip("; ")
    max_autosize_cells = 50_000
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        # Avoid expensive autosizing on large sheets (e.g., raw returns).
        if ws.max_row * ws.max_column > max_autosize_cells:
            continue
        for column_cells in ws.columns:
            max_len = max(
                len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells
            )
            col_idx = cast(int, column_cells[0].column)
            ws.column_dimensions[get_column_letter(col_idx)].width = max_len + 2

    if "Summary" in wb.sheetnames and not (
        os.environ.get("CI") or os.environ.get("PYTEST_CURRENT_TEST")
    ):
        summary_df = summary_df.copy()
        summary_df["terminal_ShortfallProb"] = summary_df.get(
            "terminal_ShortfallProb", theme.DEFAULT_SHORTFALL_PROB
        )
        ws = wb["Summary"]
        metrics = {
            "terminal_AnnReturn",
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
        }
        header = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
        for idx, col_name in enumerate(header, 1):
            if col_name in metrics:
                col_letter = get_column_letter(idx)
                for cell in ws[col_letter][1:]:
                    cell.number_format = "0.00%"

        try:
            img_bytes = figure_to_png_bytes(risk_return.make(summary_df))
            img = XLImage(io.BytesIO(img_bytes))
            ws.add_image(img, "H2")
        except (IndexError, KeyError, ValueError, RuntimeError, OSError, MemoryError):
            # Some tests pass a minimal summary without expected columns like 'Agent' or 'monthly_AnnVol'; skip chart.
            pass

    # Best-effort: embed tornado image on Sensitivity sheet
    if "Sensitivity" in wb.sheetnames:
        try:
            from ..viz import tornado

            ws = wb["Sensitivity"]
            # Values are fractional returns; render them as percent so deltas read as pp.
            sens_header = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]
            for idx, col_name in enumerate(sens_header, 1):
                if col_name in {"Base", "Minus", "Plus", "Low", "High", "DeltaAbs"}:
                    number_format = "0.00%" if col_name in {"Base", "Minus", "Plus"} else "0.000%"
                    for cell in ws[get_column_letter(idx)][1:]:
                        cell.number_format = number_format
            series: pd.Series | None = None
            if sens_df is not None and not sens_df.empty:
                if {"Parameter", "DeltaAbs"} <= set(sens_df.columns):
                    series = tornado.series_from_sensitivity(sens_df)
            if series is None:
                # Build figure from the written sheet as a fallback
                values: Any = ws.values
                df = pd.DataFrame(values)
                df.columns = df.iloc[0]
                df = df.drop(index=0)
                param_col = "Parameter" if "Parameter" in df.columns else df.columns[0]
                value_col = "DeltaAbs" if "DeltaAbs" in df.columns else df.columns[1]
                series = df.set_index(param_col)[value_col].astype(float)
            fig = tornado.make(cast(pd.Series, series))
            if os.environ.get("CI") or os.environ.get("PYTEST_CURRENT_TEST"):
                img_bytes = _ONE_PX_PNG
            else:
                img_bytes = figure_to_png_bytes(fig)
            img = XLImage(io.BytesIO(img_bytes))
            ws.add_image(img, "H2")
        except (IndexError, KeyError, ValueError, RuntimeError, OSError, MemoryError):
            # Non-fatal if renderer or data missing
            logger.warning("Failed to embed tornado chart in Sensitivity sheet", exc_info=True)

    # Best-effort: embed sunburst image on Attribution sheet
    if "Attribution" in wb.sheetnames:
        try:
            from ..viz import sunburst

            ws = wb["Attribution"]
            # Use attr_df directly instead of reconstructing from worksheet
            if attr_df is not None and not attr_df.empty:
                # Ensure required columns exist
                if {"Agent", "Sub", "Return"} <= set(attr_df.columns):
                    if os.environ.get("CI") or os.environ.get("PYTEST_CURRENT_TEST"):
                        img_bytes = _ONE_PX_PNG
                    else:
                        fig = sunburst.make(attr_df)
                        img_bytes = figure_to_png_bytes(fig)
                    img = XLImage(io.BytesIO(img_bytes))
                    ws.add_image(img, "H2")
        except (KeyError, TypeError, ValueError, RuntimeError, OSError, MemoryError):
            logger.warning("Failed to embed sunburst chart in Attribution sheet", exc_info=True)

    wb.save(filename)


def _excel_embed_figures(
    inputs_dict: Dict[str, Any],
    summary_df: pd.DataFrame,
) -> list[Any]:
    figs: list[Any] = []
    if not summary_df.empty:
        try:
            summary_for_chart = summary_df.copy()
            summary_for_chart["terminal_ShortfallProb"] = summary_for_chart.get(
                "terminal_ShortfallProb", theme.DEFAULT_SHORTFALL_PROB
            )
            figs.append(risk_return.make(summary_for_chart))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            pass

    sens_df = _optional_df(inputs_dict, "_sensitivity_df")
    if (
        sens_df is not None
        and not sens_df.empty
        and {"Parameter", "DeltaAbs"} <= set(sens_df.columns)
    ):
        try:
            from ..viz import tornado

            figs.append(tornado.make(tornado.series_from_sensitivity(sens_df)))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            pass

    attr_df = _optional_df(inputs_dict, "_attribution_df")
    if (
        attr_df is not None
        and not attr_df.empty
        and {"Agent", "Sub", "Return"} <= set(attr_df.columns)
    ):
        try:
            from ..viz import sunburst

            figs.append(sunburst.make(attr_df))
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            pass
    return figs


async def export_to_excel_async(
    inputs_dict: Dict[str, Any],
    summary_df: pd.DataFrame,
    raw_returns_dict: Dict[str, Any],
    filename: str = "Outputs.xlsx",
    *,
    pivot: bool = False,
    diff_config_df: pd.DataFrame | None = None,
    diff_metrics_df: pd.DataFrame | None = None,
    metadata: Mapping[str, Any] | None = None,
    finalize: bool = True,
) -> None:
    figs = _excel_embed_figures(inputs_dict, summary_df) if finalize else []
    await run_with_browser_png_cache(
        figs,
        lambda: export_to_excel(
            inputs_dict,
            summary_df,
            raw_returns_dict,
            filename=filename,
            pivot=pivot,
            diff_config_df=diff_config_df,
            diff_metrics_df=diff_metrics_df,
            metadata=metadata,
            finalize=finalize,
        ),
    )
