from __future__ import annotations

from numbers import Real
from typing import Any, Mapping, Tuple, TypeGuard

import pandas as pd
import pandas.api.types as pdt

from pa_core.contracts import SUMMARY_AGENT_COLUMN
from pa_core.reporting.sweep_parameter_match import (
    extract_row_parameters,
    find_unique_prior_row,
    resolve_sweep_parameter_axes,
)

_HEADLINE_METRICS = (
    "terminal_AnnReturn",
    "monthly_AnnVol",
    "monthly_VaR",
    "monthly_CVaR",
    "terminal_CVaR",
    "monthly_MaxDD",
    "terminal_ShortfallProb",
    "monthly_BreachProb",
    "monthly_TE",
)
_ID_COLUMNS = ("Agent", "Combination", "Label")


def should_build_run_diff(
    previous_manifest: Mapping[str, Any] | None,
    previous_summary: pd.DataFrame | None,
) -> bool:
    """Return whether prior-run inputs are present enough to compute a diff."""
    if previous_manifest is None and (previous_summary is None or previous_summary.empty):
        return False
    return True


def build_run_diff(
    current_manifest: Mapping[str, Any] | None,
    previous_manifest: Mapping[str, Any] | None,
    current_summary: pd.DataFrame,
    previous_summary: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build config and metric diffs between runs.

    Parameters
    ----------
    current_manifest, previous_manifest:
        Mapping objects representing manifests for current and previous runs.
    current_summary, previous_summary:
        Summary DataFrames for the runs.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        DataFrames representing config diffs and metric deltas.
    """

    def _is_numeric(value: Any) -> TypeGuard[Real]:
        return isinstance(value, Real) and not isinstance(value, bool)

    def _coerce_numeric(value: Any) -> float | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, (dict, list, tuple)):
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.endswith("%"):
                try:
                    num = pd.to_numeric(stripped.rstrip("%"), errors="coerce")
                except Exception:
                    return None
                if pd.isna(num):
                    return None
                return float(num) / 100.0
        try:
            num = pd.to_numeric(value, errors="coerce")
        except Exception:
            return None
        if pd.isna(num):
            return None
        return float(num)

    def _series_has_numeric(series: pd.Series) -> bool:
        try:
            if pdt.is_object_dtype(series) or pdt.is_string_dtype(series):
                as_str = series.astype(str)
                cleaned = as_str.str.replace("%", "", regex=False)
                numeric = pd.to_numeric(cleaned, errors="coerce")
            else:
                numeric = pd.to_numeric(series, errors="coerce")
        except Exception:
            return False
        return bool(numeric.notna().any())

    cfg_cur = current_manifest.get("config", {}) if current_manifest else {}
    cfg_prev = previous_manifest.get("config", {}) if previous_manifest else {}

    config_records: list[dict[str, Any]] = []
    for key in sorted(set(cfg_cur) | set(cfg_prev)):
        cur_val = cfg_cur.get(key)
        prev_val = cfg_prev.get(key)
        if cur_val != prev_val:
            delta: float | str = ""
            cur_num = _coerce_numeric(cur_val)
            prev_num = _coerce_numeric(prev_val)
            if cur_num is not None and prev_num is not None:
                delta = cur_num - prev_num
            config_records.append(
                {
                    "Parameter": key,
                    "Current": cur_val,
                    "Previous": prev_val,
                    "Delta": delta,
                }
            )
    cfg_diff_df = pd.DataFrame(config_records)

    def _append_metric_pairs(cur_row: pd.Series, prev_row: pd.Series, metrics: list[str]) -> None:
        id_cols = [
            col
            for col in _ID_COLUMNS
            if col in cur_row.index and col in prev_row.index
        ]
        for col in metrics:
            cur_val = _coerce_numeric(cur_row[col])
            prev_val = _coerce_numeric(prev_row[col])
            if cur_val is None or prev_val is None:
                continue
            record: dict[str, Any] = {
                "Metric": col,
                "Current": cur_val,
                "Previous": prev_val,
                "Delta": cur_val - prev_val,
            }
            for id_col in id_cols:
                record[id_col] = cur_row[id_col]
            metric_records.append(record)

    metric_records: list[dict[str, Any]] = []
    if not current_summary.empty and not previous_summary.empty:
        id_cols = [
            col
            for col in _ID_COLUMNS
            if col in current_summary.columns and col in previous_summary.columns
        ]

        common = [
            c for c in current_summary.columns if c in previous_summary.columns and c not in id_cols
        ]
        numeric = [
            c
            for c in common
            if (pdt.is_numeric_dtype(current_summary[c]) or _series_has_numeric(current_summary[c]))
            and (
                pdt.is_numeric_dtype(previous_summary[c])
                or _series_has_numeric(previous_summary[c])
            )
        ]
        metrics = [c for c in _HEADLINE_METRICS if c in numeric] or numeric

        current_param_cols, current_missing_axes = resolve_sweep_parameter_axes(
            current_summary, current_manifest
        )
        prior_param_cols, prior_missing_axes = resolve_sweep_parameter_axes(
            previous_summary, previous_manifest
        )
        param_cols_aligned = bool(
            current_param_cols
            and current_param_cols == prior_param_cols
            and not current_missing_axes
            and not prior_missing_axes
        )
        incompatible_sweep_axes = bool(
            (current_missing_axes and (prior_param_cols or prior_missing_axes))
            or (prior_missing_axes and (current_param_cols or current_missing_axes))
            or (
                current_param_cols
                and prior_param_cols
                and current_param_cols != prior_param_cols
            )
        )

        if param_cols_aligned:
            param_cols = current_param_cols
            for _, cur_row in current_summary.iterrows():
                    params = extract_row_parameters(cur_row, param_cols)
                    if any(params[col] is None for col in param_cols):
                        continue
                    agent = (
                        str(cur_row[SUMMARY_AGENT_COLUMN])
                        if SUMMARY_AGENT_COLUMN in cur_row.index
                        else None
                    )
                    prev_row = find_unique_prior_row(
                        previous_summary,
                        param_cols=param_cols,
                        params=params,
                        agent=agent,
                    )
                    if prev_row is None:
                        continue
                    _append_metric_pairs(cur_row, prev_row, metrics)
        elif incompatible_sweep_axes:
            pass
        elif id_cols:
            current_keys = current_summary[id_cols].apply(tuple, axis=1)
            prev_keys = previous_summary[id_cols].apply(tuple, axis=1)
            current_ids = list(dict.fromkeys(current_keys.tolist()))
            prev_ids = set(prev_keys.tolist())
            common_ids = [key for key in current_ids if key in prev_ids]
            prev_map: dict[tuple[Any, ...], pd.Series] = {}
            for idx, key in enumerate(prev_keys.tolist()):
                if key not in prev_map:
                    prev_map[key] = previous_summary.iloc[idx]
            for key in common_ids:
                mask = current_keys.apply(lambda x, k=key: x == k)
                cur_row = current_summary[mask].iloc[0]
                prev_row = prev_map.get(key)
                if prev_row is None:
                    continue
                _append_metric_pairs(cur_row, prev_row, metrics)
            if (
                not metric_records
                and len(current_summary) == 1
                and len(previous_summary) == 1
            ):
                _append_metric_pairs(current_summary.iloc[0], previous_summary.iloc[0], metrics)
        elif len(current_summary) == 1 and len(previous_summary) == 1:
            _append_metric_pairs(current_summary.iloc[0], previous_summary.iloc[0], metrics)
        elif not id_cols:
            _append_metric_pairs(current_summary.iloc[0], previous_summary.iloc[0], metrics)
    metric_diff_df = pd.DataFrame(metric_records)
    return cfg_diff_df, metric_diff_df
