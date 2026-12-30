"""Run-to-run comparison helpers for Results page LLM panel."""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import numpy as np
import pandas as pd

from pa_core.contracts import (
    SUMMARY_AGENT_COLUMN,
    SUMMARY_BREACH_PROB_COLUMN,
    SUMMARY_COMBINATION_COLUMN,
    SUMMARY_COMBINATION_ID_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_REQUIRED_COLUMNS,
    SUMMARY_SHEET_NAME,
    SUMMARY_TE_COLUMN,
    SUMMARY_TOTAL_AGENT_LABEL,
    SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
    PortfolioTotalSelection,
    list_summary_combinations,
    select_portfolio_total,
    select_portfolio_total_metrics,
    sweep_combination_label,
)
from pa_core.llm.langsmith_fleet import (
    FleetContext,
    config_fingerprint,
    hash_reference,
    record_fleet_event,
)
from pa_core.llm.prompts import build_comparison_prompt
from pa_core.llm.provider import LLMProviderConfig
from pa_core.llm.result_explain import _sanitize_error_message
from pa_core.llm.tracing import langsmith_tracing_context, resolve_trace_reference
from pa_core.manifest import resolve_prior_output_path

# Substantive LLM requests use a user/human turn so Anthropic payloads keep
# nonempty conversational messages (system-only content leaves messages empty).
LLM_USER_PROMPT_MESSAGE_SPEC: tuple[tuple[str, str], ...] = (("human", "{prompt}"),)

logger = logging.getLogger(__name__)

DEFAULT_COMPARISON_QUESTIONS = """Compare the current and previous runs and explain:
1. Main performance drivers and constraint effects.
2. Changes in tracking error, breach probability, and CVaR.
3. Whether parameter changes likely improved risk-adjusted outcomes.
4. One practical next run to test."""

_CLI_DIFF_KEYS: tuple[str, ...] = (
    "capital",
    "total_capital",
    "weights",
    "distribution",
    "return_distribution",
    "vol_distribution",
)

_WIZARD_KEYS: tuple[str, ...] = (
    "wizard",
    "wizard_config",
    "wizard_inputs",
)
_MISSING = object()


@dataclass(frozen=True)
class CompareRunsPayload:
    """Serializable payload used by the comparison panel exports."""

    config_diff: str
    metric_catalog_a: dict[str, float]
    metric_catalog_b: dict[str, float]
    prompt: str
    questions: str
    prior_manifest_path: str | None
    prior_summary_path: str | None
    status: str = "success"
    error_category: str | None = None
    combination: str | None = None
    prior_combination: str | None = None
    withheld_reason: str | None = None


def load_prior_manifest(
    manifest_data: Mapping[str, Any] | None,
) -> tuple[dict[str, Any] | None, Path | None]:
    """Load the prior-run manifest referenced by ``manifest_data['previous_run']``.

    Returns ``(prior_manifest, prior_manifest_path)``. If no usable previous-run
    reference is present, returns ``(None, None)``. If a path is present but
    missing or not a file, returns ``(None, path)``.

    Notes
    -----
    This function intentionally raises read/parse errors (for example
    ``PermissionError`` and ``json.JSONDecodeError``) so callers can decide how
    to surface unreadable artifact details.
    """

    if manifest_data is None:
        return None, None

    prev_ref = manifest_data.get("previous_run")
    if not isinstance(prev_ref, str) or not prev_ref.strip():
        return None, None

    prev_manifest_path = Path(prev_ref).expanduser()
    if not prev_manifest_path.exists() or not prev_manifest_path.is_file():
        return None, prev_manifest_path

    loaded = json.loads(prev_manifest_path.read_text())
    if not isinstance(loaded, dict):
        return None, prev_manifest_path
    return loaded, prev_manifest_path


def _prior_output_path(
    prior_manifest: Mapping[str, Any] | None,
    *,
    manifest_path: Path | None = None,
) -> Path | None:
    """Resolve the prior workbook path via the shared artifact-first rule."""

    return resolve_prior_output_path(prior_manifest, manifest_path=manifest_path)


def load_prior_summary(
    prior_manifest: Mapping[str, Any] | None,
    *,
    manifest_path: Path | None = None,
) -> tuple[pd.DataFrame | None, Path | None]:
    """Load prior Summary sheet referenced by prior manifest output path.

    Relative output paths are resolved from the prior manifest directory. Older
    manifests often record ``cli_args.output`` as a run-local path, while the
    dashboard process may be launched from a different working directory.
    """

    output_path = _prior_output_path(prior_manifest, manifest_path=manifest_path)
    if output_path is None:
        return None, None
    if not output_path.exists() or not output_path.is_file():
        return None, output_path

    frame = pd.read_excel(output_path, sheet_name=SUMMARY_SHEET_NAME)
    return frame, output_path


def _format_value(value: Any) -> str:
    if value is _MISSING:
        return "<missing>"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _diff_line(label: str, old: Any, new: Any) -> str:
    return f"- {label}: {_format_value(old)} -> {_format_value(new)}"


def _seed_diff(current_manifest: Mapping[str, Any], prior_manifest: Mapping[str, Any]) -> list[str]:
    old = prior_manifest.get("seed")
    new = current_manifest.get("seed")
    if old == new:
        return []
    return [_diff_line("seed", old, new)]


def _cli_args_diff(
    current_manifest: Mapping[str, Any],
    prior_manifest: Mapping[str, Any],
) -> list[str]:
    current_cli = current_manifest.get("cli_args")
    prior_cli = prior_manifest.get("cli_args")
    if not isinstance(current_cli, Mapping) or not isinstance(prior_cli, Mapping):
        return []

    lines: list[str] = []
    for key in _CLI_DIFF_KEYS:
        old = prior_cli.get(key)
        new = current_cli.get(key)
        if old != new and (old is not None or new is not None):
            lines.append(_diff_line(f"cli_args.{key}", old, new))
    return lines


def _flatten_mapping(prefix: str, value: Mapping[str, Any], out: dict[str, Any]) -> None:
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(child, Mapping):
            _flatten_mapping(path, child, out)
        else:
            out[path] = child


def _wizard_diff(
    current_manifest: Mapping[str, Any],
    prior_manifest: Mapping[str, Any],
) -> list[str]:
    current_flat: dict[str, Any] = {}
    prior_flat: dict[str, Any] = {}

    for key in _WIZARD_KEYS:
        current_value = current_manifest.get(key)
        prior_value = prior_manifest.get(key)
        if isinstance(current_value, Mapping):
            _flatten_mapping(key, current_value, current_flat)
        if isinstance(prior_value, Mapping):
            _flatten_mapping(key, prior_value, prior_flat)

    lines: list[str] = []
    for path in sorted(set(current_flat) | set(prior_flat)):
        old = prior_flat.get(path)
        new = current_flat.get(path)
        if old != new:
            lines.append(_diff_line(path, old, new))
    return lines


def _config_snapshot_path_label(path: tuple[str, ...]) -> str:
    """Render a config path without conflating literal dots and nesting."""

    label = "config"
    for key in path:
        if key.isidentifier():
            label += f".{key}"
        else:
            label += f"[{json.dumps(key, ensure_ascii=False)}]"
    return label


def _flatten_config_snapshot(
    value: Mapping[str, Any],
    path: tuple[str, ...],
    out: dict[tuple[str, ...], Any],
) -> None:
    """Flatten persisted config mappings while retaining empty mapping leaves."""

    if not value:
        # The root exists in both manifests; only nested empty mappings are leaves.
        if path:
            out[path] = {}
        return
    for key in sorted(value, key=str):
        child = value[key]
        child_path = (*path, str(key))
        if isinstance(child, Mapping):
            _flatten_config_snapshot(child, child_path, out)
        else:
            out[child_path] = child


def _config_snapshot_diff(
    current_manifest: Mapping[str, Any],
    prior_manifest: Mapping[str, Any],
) -> list[str]:
    """Compare persisted configuration snapshots without consulting mutable YAML files."""

    current_config = current_manifest.get("config")
    prior_config = prior_manifest.get("config")
    if not isinstance(current_config, Mapping) or not isinstance(prior_config, Mapping):
        return []

    current_flat: dict[tuple[str, ...], Any] = {}
    prior_flat: dict[tuple[str, ...], Any] = {}
    _flatten_config_snapshot(current_config, (), current_flat)
    _flatten_config_snapshot(prior_config, (), prior_flat)

    lines: list[str] = []
    for path in sorted(set(current_flat) | set(prior_flat)):
        old = prior_flat.get(path, _MISSING)
        new = current_flat.get(path, _MISSING)
        if old != new:
            # Snapshot floats must round-trip: the compact legacy formatter can
            # make distinct persisted values appear identical in prompts/exports.
            old_text = "<missing>" if old is _MISSING else str(old)
            new_text = "<missing>" if new is _MISSING else str(new)
            lines.append(f"- {_config_snapshot_path_label(path)}: {old_text} -> {new_text}")
    return lines


def format_config_diff(
    current_manifest: Mapping[str, Any] | None,
    prior_manifest: Mapping[str, Any] | None,
) -> str:
    """Build one human-readable diff block across persisted run inputs."""

    if not isinstance(current_manifest, Mapping) or not isinstance(prior_manifest, Mapping):
        return "No config differences available."

    lines = (
        _seed_diff(current_manifest, prior_manifest)
        + _cli_args_diff(current_manifest, prior_manifest)
        + _wizard_diff(current_manifest, prior_manifest)
        + _config_snapshot_diff(current_manifest, prior_manifest)
    )
    if not lines:
        return "No config differences detected."
    return "\n".join(lines)


_COMPARE_METRIC_COLUMNS: tuple[str, ...] = (
    SUMMARY_TE_COLUMN,
    SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_BREACH_PROB_COLUMN,
)

_LEGACY_SUMMARY_METRIC_COLUMNS: frozenset[str] = frozenset(
    {
        "AnnReturn",
        "ExcessReturn",
        "AnnVol",
        "VaR",
        "CVaR",
        "TerminalCVaR",
        "MaxDD",
        "TimeUnderWater",
        "BreachProb",
        "BreachCount",
        "BreachCountPath0",
        "ShortfallProb",
        "TrackingErr",
        "TE",
    }
)

_NON_PARAMETER_SUMMARY_COLUMNS: frozenset[str] = frozenset(
    {
        *SUMMARY_REQUIRED_COLUMNS,
        *_LEGACY_SUMMARY_METRIC_COLUMNS,
        SUMMARY_COMBINATION_COLUMN,
        SUMMARY_COMBINATION_ID_COLUMN,
        "Label",
    }
)

_ANALYSIS_MODE_SWEEP_PARAMETERS: Mapping[str, tuple[str, ...]] = {
    "capital": ("external_pa_capital", "active_ext_capital", "internal_pa_capital"),
    "returns": ("mu_H", "sigma_H", "mu_E", "sigma_E"),
    "alpha_shares": ("theta_extpa", "active_share"),
    "vol_mult": ("sigma_H", "sigma_E", "sigma_M"),
}

_PARAMETER_MATCH_REASON_PREFIX = "sweep parameter match:"


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def _normalize_parameter_scalar(value: Any) -> Any:
    if _is_missing_scalar(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _parameter_values_match(left: Any, right: Any) -> bool:
    if _is_missing_scalar(left) or _is_missing_scalar(right):
        return False
    left_is_bool = isinstance(left, (bool, np.bool_))
    right_is_bool = isinstance(right, (bool, np.bool_))
    if left_is_bool or right_is_bool:
        return left_is_bool and right_is_bool and bool(left) == bool(right)
    if isinstance(left, (Real, np.number)) and isinstance(right, (Real, np.number)):
        return math.isclose(float(left), float(right), rel_tol=1e-9, abs_tol=1e-12)
    return bool(left == right)


def _format_parameter_point(point: Mapping[str, Any]) -> str:
    return ", ".join(f"{key}={_format_value(point[key])}" for key in sorted(point))


def _summary_combination_labels(summary_df: pd.DataFrame) -> pd.Series | None:
    if SUMMARY_COMBINATION_COLUMN in summary_df.columns:
        return summary_df[SUMMARY_COMBINATION_COLUMN].map(
            lambda value: None if value is None or pd.isna(value) else str(value).strip() or None
        )
    if SUMMARY_COMBINATION_ID_COLUMN in summary_df.columns:

        def _norm_id(value: Any) -> str | None:
            if value is None or pd.isna(value):
                return None
            if isinstance(value, (bool, np.bool_)):
                return str(bool(value))
            if isinstance(value, (int, np.integer)):
                return sweep_combination_label(int(value))
            if isinstance(value, (float, np.floating)):
                num = float(value)
                return sweep_combination_label(int(num) if num.is_integer() else num)
            text = str(value).strip()
            if not text:
                return None
            return sweep_combination_label(text) if text.isdigit() else text

        return summary_df[SUMMARY_COMBINATION_ID_COLUMN].map(_norm_id)
    return None


def _manifest_sweep_parameter_keys(manifest: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(manifest, Mapping):
        return ()
    cfg = manifest.get("config")
    if not isinstance(cfg, Mapping):
        return ()
    sweep_cfg = cfg.get("sweep")
    if isinstance(sweep_cfg, Mapping):
        params = sweep_cfg.get("parameters")
        if isinstance(params, Mapping) and params:
            return tuple(sorted(str(key) for key in params))
    analysis_mode = cfg.get("analysis_mode")
    if isinstance(analysis_mode, str) and analysis_mode in _ANALYSIS_MODE_SWEEP_PARAMETERS:
        return tuple(sorted(_ANALYSIS_MODE_SWEEP_PARAMETERS[analysis_mode]))
    return ()


def _column_constant_within_combinations(
    summary_df: pd.DataFrame, column: str, combo_labels: pd.Series
) -> bool:
    grouped_values: dict[str, Any] = {}
    for label, value in zip(combo_labels.tolist(), summary_df[column].tolist(), strict=True):
        if label is None:
            continue
        if label not in grouped_values:
            grouped_values[label] = value
        elif _is_missing_scalar(grouped_values[label]) and _is_missing_scalar(value):
            continue
        elif not _parameter_values_match(grouped_values[label], value):
            return False
    return bool(grouped_values)


def _resolve_sweep_parameter_axes(
    summary_df: pd.DataFrame,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(present_param_cols, missing_declared_cols)`` for a sweep Summary.

    When ``manifest`` declares sweep parameter axes, absent declared columns are
    reported in ``missing_declared_cols`` instead of being silently dropped,
    while ``present_param_cols`` only lists columns present in ``summary_df``.
    """

    if not isinstance(summary_df, pd.DataFrame) or summary_df.empty:
        return (), ()
    combo_labels = _summary_combination_labels(summary_df)
    if combo_labels is None or not combo_labels.notna().any():
        return (), ()

    declared = _manifest_sweep_parameter_keys(manifest)
    if declared:
        present = tuple(key for key in declared if key in summary_df.columns)
        missing = tuple(key for key in declared if key not in summary_df.columns)
        return present, missing

    inferred: list[str] = []
    for col in summary_df.columns:
        col_name = str(col)
        if col_name in _NON_PARAMETER_SUMMARY_COLUMNS:
            continue
        if col_name.startswith(("monthly_", "terminal_", "Unnamed:")):
            continue
        if _column_constant_within_combinations(summary_df, col_name, combo_labels):
            inferred.append(col_name)
    return tuple(sorted(inferred)), ()


def _sweep_parameter_columns(
    summary_df: pd.DataFrame,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """Identify sweep parameter columns attached to a sweep Summary DataFrame."""

    present, _ = _resolve_sweep_parameter_axes(summary_df, manifest)
    return present


def _row_at_selection(summary_df: pd.DataFrame, selection: PortfolioTotalSelection) -> pd.Series:
    row_or_df = summary_df.loc[selection.row_index]
    if isinstance(row_or_df, pd.DataFrame):
        candidates = row_or_df
        if SUMMARY_AGENT_COLUMN in candidates.columns:
            agent = candidates[SUMMARY_AGENT_COLUMN].astype(str).str.strip().str.lower()
            totals = candidates[(agent == SUMMARY_TOTAL_AGENT_LABEL.lower()).to_numpy()]
            if not totals.empty:
                candidates = totals
        if selection.combination is not None:
            labels = _summary_combination_labels(candidates)
            if labels is not None:
                matched = candidates[(labels == selection.combination).to_numpy()]
                if not matched.empty:
                    candidates = matched
        return candidates.iloc[0]
    return row_or_df


def _extract_row_parameters(
    row: pd.Series,
    param_cols: tuple[str, ...],
) -> dict[str, Any]:
    return {col: _normalize_parameter_scalar(row[col]) for col in param_cols}


def _match_prior_selection_by_parameters(
    current_summary: pd.DataFrame,
    current_selection: PortfolioTotalSelection,
    prior_summary: pd.DataFrame,
    *,
    current_manifest: Mapping[str, Any] | None = None,
    prior_manifest: Mapping[str, Any] | None = None,
) -> tuple[PortfolioTotalSelection | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Match a resolved current sweep selection to ``prior_summary`` by parameter point.

    Returns ``(prior_selection, current_params, prior_params)``. When neither
    summary carries sweep parameter columns, returns ``(None, None, None)`` so
    callers fall back to combination-label matching.
    """

    current_param_cols, current_missing_axes = _resolve_sweep_parameter_axes(
        current_summary, current_manifest
    )
    prior_param_cols, prior_missing_axes = _resolve_sweep_parameter_axes(
        prior_summary, prior_manifest
    )
    if (
        not current_param_cols
        and not prior_param_cols
        and not current_missing_axes
        and not prior_missing_axes
    ):
        return None, None, None

    current_params = (
        _extract_row_parameters(
            _row_at_selection(current_summary, current_selection), current_param_cols
        )
        if current_param_cols and current_selection.row_index is not None
        else None
    )

    if (
        not isinstance(prior_summary, pd.DataFrame)
        or SUMMARY_AGENT_COLUMN not in prior_summary.columns
    ):
        return None, current_params, None
    prior_agent = prior_summary[SUMMARY_AGENT_COLUMN].astype(str).str.strip().str.lower()
    prior_totals = prior_summary[prior_agent == SUMMARY_TOTAL_AGENT_LABEL.lower()]
    if prior_totals.empty:
        return None, current_params, None

    prior_available = list_summary_combinations(prior_summary)
    combo_desc = (
        f" for current combination '{current_selection.combination}'"
        if current_selection.combination is not None
        else ""
    )
    if current_missing_axes or prior_missing_axes:
        missing_parts: list[str] = []
        if current_missing_axes:
            missing_parts.append(
                "current summary is missing declared sweep parameter column(s) "
                f"({', '.join(current_missing_axes)})"
            )
        if prior_missing_axes:
            missing_parts.append(
                "prior summary is missing declared sweep parameter column(s) "
                f"({', '.join(prior_missing_axes)})"
            )
        return (
            PortfolioTotalSelection(
                status="missing_combination",
                combination=None,
                available_combinations=prior_available,
                metrics={},
                reason=(
                    f"{_PARAMETER_MATCH_REASON_PREFIX} {' and '.join(missing_parts)}{combo_desc}"
                ),
            ),
            current_params,
            None,
        )

    if not current_param_cols and prior_param_cols:
        if len(prior_totals) > 1:
            return (
                PortfolioTotalSelection(
                    status="ambiguous",
                    combination=None,
                    available_combinations=prior_available,
                    metrics={},
                    reason=(
                        f"{_PARAMETER_MATCH_REASON_PREFIX} prior summary has multiple sweep Total rows "
                        f"(parameters: {', '.join(prior_param_cols)}; "
                        f"available combinations: {', '.join(prior_available)}) "
                        "without an unambiguous parameter match"
                    ),
                ),
                None,
                None,
            )
        return (
            PortfolioTotalSelection(
                status="missing_combination",
                combination=None,
                available_combinations=prior_available,
                metrics={},
                reason=(
                    f"{_PARAMETER_MATCH_REASON_PREFIX} current summary has no sweep parameter columns "
                    f"to match prior sweep parameters ({', '.join(prior_param_cols)})"
                ),
            ),
            None,
            None,
        )

    if current_param_cols != prior_param_cols:
        prior_desc = ", ".join(prior_param_cols) if prior_param_cols else "<none>"
        current_desc = ", ".join(current_param_cols)
        return (
            PortfolioTotalSelection(
                status="missing_combination",
                combination=None,
                available_combinations=prior_available,
                metrics={},
                reason=(
                    f"{_PARAMETER_MATCH_REASON_PREFIX} current sweep parameters ({current_desc}) "
                    f"do not match prior sweep parameters ({prior_desc}){combo_desc}"
                ),
            ),
            current_params,
            None,
        )

    assert current_params is not None
    missing_current_values = tuple(col for col in current_param_cols if current_params[col] is None)
    if missing_current_values:
        return (
            PortfolioTotalSelection(
                status="missing_combination",
                combination=None,
                available_combinations=prior_available,
                metrics={},
                reason=(
                    f"{_PARAMETER_MATCH_REASON_PREFIX} current selection has missing "
                    f"sweep parameter value(s) ({', '.join(missing_current_values)}){combo_desc}"
                ),
            ),
            current_params,
            None,
        )

    prior_labels = _summary_combination_labels(prior_totals)
    matched_positions: list[int] = []
    for pos in range(len(prior_totals)):
        prior_row = prior_totals.iloc[pos]
        if all(
            _parameter_values_match(current_params[col], prior_row[col])
            for col in current_param_cols
        ):
            matched_positions.append(pos)

    point_text = _format_parameter_point(current_params)

    if not matched_positions:
        available_suffix = (
            f" (available prior combinations: {', '.join(prior_available)})"
            if prior_available
            else ""
        )
        return (
            PortfolioTotalSelection(
                status="missing_combination",
                combination=None,
                available_combinations=prior_available,
                metrics={},
                reason=(
                    f"{_PARAMETER_MATCH_REASON_PREFIX} prior summary does not contain matching "
                    f"parameter point ({point_text}){combo_desc}{available_suffix}"
                ),
            ),
            current_params,
            None,
        )

    if len(matched_positions) > 1:
        matched_labels = [
            str(prior_labels.iloc[pos])
            for pos in matched_positions
            if prior_labels is not None and prior_labels.iloc[pos] is not None
        ]
        matched_suffix = (
            f" (matching prior combinations: {', '.join(matched_labels)})" if matched_labels else ""
        )
        return (
            PortfolioTotalSelection(
                status="ambiguous",
                combination=None,
                available_combinations=prior_available,
                metrics={},
                reason=(
                    f"{_PARAMETER_MATCH_REASON_PREFIX} prior summary has multiple Total rows "
                    f"matching parameter point ({point_text}){combo_desc}{matched_suffix}"
                ),
            ),
            current_params,
            None,
        )

    matched_pos = matched_positions[0]
    matched_row = prior_totals.iloc[matched_pos]
    matched_label = (
        str(prior_labels.iloc[matched_pos])
        if prior_labels is not None and prior_labels.iloc[matched_pos] is not None
        else None
    )
    prior_selection = select_portfolio_total(
        prior_summary, _COMPARE_METRIC_COLUMNS, combination=matched_label
    )
    prior_params = _extract_row_parameters(matched_row, prior_param_cols)
    return prior_selection, current_params, prior_params


def build_metric_catalog(
    summary_df: pd.DataFrame,
    *,
    combination: str | int | None = None,
) -> dict[str, float]:
    """Extract compact metrics used by compare/explain output."""

    if not isinstance(summary_df, pd.DataFrame):
        raise TypeError("summary_df must be a pandas DataFrame")

    return select_portfolio_total_metrics(
        summary_df, _COMPARE_METRIC_COLUMNS, combination=combination
    )


def _omitted_combination_request(combination: str | int | None) -> str | int | None:
    """Treat whitespace-only combination requests as omitted.

    Integer sweep labels and explicit non-blank overrides are preserved.
    """

    if combination is None or isinstance(combination, bool):
        return None
    if isinstance(combination, int):
        return combination
    if isinstance(combination, float) and combination.is_integer():
        return int(combination)
    text = str(combination).strip()
    return text if text else None


def resolve_comparison_combination_requests(
    current_summary: pd.DataFrame,
    *,
    combination: str | int | None = None,
    prior_combination: str | int | None = None,
    prior_summary: pd.DataFrame | None = None,
    current_manifest: Mapping[str, Any] | None = None,
    prior_manifest: Mapping[str, Any] | None = None,
) -> tuple[str | int | None, str | int | None]:
    """Resolve effective combination requests for compare execution and cache identity."""

    requested_combination = _omitted_combination_request(combination)
    current_selection = select_portfolio_total(
        current_summary, _COMPARE_METRIC_COLUMNS, combination=requested_combination
    )
    requested_prior_override = _omitted_combination_request(prior_combination)
    if requested_prior_override is not None:
        return requested_combination, requested_prior_override

    if prior_summary is not None and current_selection.is_resolved:
        param_prior_selection, _, _ = _match_prior_selection_by_parameters(
            current_summary,
            current_selection,
            prior_summary,
            current_manifest=current_manifest,
            prior_manifest=prior_manifest,
        )
        if param_prior_selection is not None:
            return (
                requested_combination,
                param_prior_selection.combination if param_prior_selection.is_resolved else None,
            )

    requested_prior_combination = (
        requested_combination
        if requested_combination is not None
        else (current_selection.combination if current_selection.is_resolved else None)
    )
    return requested_combination, requested_prior_combination


def _describe_selection_issue(
    side: str,
    selection: PortfolioTotalSelection,
    requested: str | int | None,
) -> str:
    if selection.reason and selection.reason.startswith(_PARAMETER_MATCH_REASON_PREFIX):
        return selection.reason.removeprefix(_PARAMETER_MATCH_REASON_PREFIX).strip()
    if selection.status == "ambiguous":
        if selection.available_combinations:
            available = ", ".join(selection.available_combinations)
            return (
                f"{side} summary has multiple Total rows "
                f"(available combinations: {available}) without an unambiguous selection"
            )
        return f"{side} summary has multiple Total rows without combination identifiers"
    if requested is not None:
        if selection.available_combinations:
            available = ", ".join(selection.available_combinations)
            return (
                f"{side} summary does not contain combination '{requested}' "
                f"(available combinations: {available})"
            )
        return f"{side} summary does not contain combination '{requested}'"
    return selection.reason or f"{side} summary selection could not be resolved"


def _build_withheld_comparison_text(
    *,
    reasons: list[str],
    current_summary: pd.DataFrame,
    prior_summary: pd.DataFrame,
    current_selection: PortfolioTotalSelection,
    prior_selection: PortfolioTotalSelection,
    current_manifest: Mapping[str, Any] | None = None,
    prior_manifest: Mapping[str, Any] | None = None,
) -> str:
    current_param_cols, current_missing_axes = _resolve_sweep_parameter_axes(
        current_summary, current_manifest
    )
    prior_param_cols, prior_missing_axes = _resolve_sweep_parameter_axes(
        prior_summary, prior_manifest
    )
    uses_sweep_params = bool(
        current_param_cols or current_missing_axes or prior_param_cols or prior_missing_axes
    )
    shared: list[str] = []
    if uses_sweep_params:
        for combo in current_selection.available_combinations:
            current_pick = select_portfolio_total(
                current_summary, _COMPARE_METRIC_COLUMNS, combination=combo
            )
            if not current_pick.is_resolved:
                continue
            prior_pick, _, _ = _match_prior_selection_by_parameters(
                current_summary,
                current_pick,
                prior_summary,
                current_manifest=current_manifest,
                prior_manifest=prior_manifest,
            )
            if prior_pick is not None and prior_pick.is_resolved:
                shared.append(combo)
    else:
        candidate_labels = sorted(
            set(current_selection.available_combinations)
            & set(prior_selection.available_combinations)
        )
        for combo in candidate_labels:
            current_pick = select_portfolio_total(
                current_summary, _COMPARE_METRIC_COLUMNS, combination=combo
            )
            prior_pick = select_portfolio_total(
                prior_summary, _COMPARE_METRIC_COLUMNS, combination=combo
            )
            if current_pick.is_resolved and prior_pick.is_resolved:
                shared.append(combo)
    duplicate_total_sides: list[str] = []
    if current_selection.status == "ambiguous" and not current_selection.available_combinations:
        duplicate_total_sides.append("current")
    if prior_selection.status == "ambiguous" and not prior_selection.available_combinations:
        duplicate_total_sides.append("prior")
    duplicate_note = ""
    if duplicate_total_sides:
        duplicate_note = (
            " Duplicate Total rows without distinct combination labels on "
            f"{' and '.join(duplicate_total_sides)} prevent a matching sweep-point comparison."
        )
    if shared:
        guidance = (
            f"Guidance: Choose a shared combination ({', '.join(shared)}) in Results or pass "
            "`combination=<label>` to compare matching sweep points."
        )
    elif current_selection.available_combinations or prior_selection.available_combinations:
        parts: list[str] = []
        if current_selection.available_combinations:
            parts.append(f"current: {', '.join(current_selection.available_combinations)}")
        if prior_selection.available_combinations:
            parts.append(f"prior: {', '.join(prior_selection.available_combinations)}")
        guidance = (
            "Guidance: Choose a matching sweep combination or pass explicit `combination` / "
            f"`prior_combination` values ({'; '.join(parts)})."
            f"{duplicate_note}"
        )
    else:
        guidance = (
            "Guidance: Ensure both Summary sheets identify each sweep combination (e.g. via "
            "the `Combination` column) and select one combination before comparing."
            f"{duplicate_note}"
        )
    reason_block = "\n".join(f"- {reason}" for reason in reasons)
    return (
        "Comparison withheld: cannot compare runs without an unambiguous portfolio Total on "
        "both sides.\n"
        f"{reason_block}\n\n"
        f"{guidance}"
    )


def _heuristic_compare_text(
    *,
    config_diff: str,
    metrics_a: Mapping[str, float],
    metrics_b: Mapping[str, float],
    questions: str,
    combination: str | None = None,
    prior_combination: str | None = None,
) -> str:
    deltas: list[str] = []
    for key in sorted(set(metrics_a) & set(metrics_b)):
        old = metrics_b[key]
        new = metrics_a[key]
        delta = new - old
        deltas.append(f"- {key}: prior={old:.4%}, current={new:.4%}, delta={delta:+.4%}")

    delta_block = "\n".join(deltas) if deltas else "- No shared numeric metrics found."
    combination_line = ""
    if combination is not None or prior_combination is not None:
        if combination == prior_combination:
            combination_line = f"Combination: {combination}\n"
        else:
            combination_line = (
                f"Combination: current={combination or '<unset>'}, "
                f"prior={prior_combination or '<unset>'}\n"
            )
    return (
        "Run-to-run comparison summary:\n"
        f"{combination_line}"
        f"Questions: {questions.strip() or 'default comparison questions'}\n\n"
        f"Config differences:\n{config_diff}\n\n"
        f"Metric deltas:\n{delta_block}"
    )


def _invoke_comparison_llm(
    prompt: str,
    *,
    provider_config: LLMProviderConfig | None = None,
    provider_name: str | None,
    model_name: str | None,
    api_key: str | None,
    provider_credentials: Mapping[str, str] | None = None,
) -> str:
    """Try an actual LLM invocation when langchain providers are installed."""

    # Optional dependency path; callers fall back to heuristic text on import/runtime errors.
    from pa_core.llm.provider import create_llm

    if provider_config is None:
        provider = (provider_name or "openai").strip().lower()
        credentials = dict(provider_credentials or {})
        resolved_key = api_key or credentials.get("api_key") or _default_provider_api_key(provider)
        if isinstance(resolved_key, str) and resolved_key.strip():
            credentials["api_key"] = resolved_key
        provider_config = LLMProviderConfig(
            provider_name=provider,
            credentials=credentials,
            model_name=model_name or None,
        )

    llm = create_llm(provider_config)

    from langchain_core.prompts import ChatPromptTemplate

    chain = ChatPromptTemplate.from_messages(list(LLM_USER_PROMPT_MESSAGE_SPEC)) | llm
    response = chain.invoke({"prompt": prompt})
    content = getattr(response, "content", None)
    return str(content or response).strip()


def _default_provider_api_key(provider_name: str) -> str | None:
    env_by_provider = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "CLAUDE_API_STRANSKE",
        "azure_openai": "PA_STREAMLIT_API_KEY",
    }
    env_name = env_by_provider.get(provider_name.strip().lower())
    return os.getenv(env_name) if env_name else None


def compare_runs(
    *,
    current_summary: pd.DataFrame,
    current_manifest: Mapping[str, Any] | None,
    questions: str,
    combination: str | int | None = None,
    prior_combination: str | int | None = None,
    provider_name: str | None = None,
    model_name: str | None = None,
    api_key: str | None = None,
    provider_config: LLMProviderConfig | None = None,
    provider_credentials: Mapping[str, str] | None = None,
    prior_summary: pd.DataFrame | None = None,
    prior_manifest: Mapping[str, Any] | None = None,
) -> tuple[str, str | None, CompareRunsPayload]:
    """Generate run comparison output and optional trace URL for Results panel."""

    questions = questions.strip() or DEFAULT_COMPARISON_QUESTIONS
    resolved_prior_manifest: dict[str, Any] | None
    prior_manifest_path: Path | None = None
    if isinstance(prior_manifest, Mapping):
        resolved_prior_manifest = dict(prior_manifest)
        if isinstance(current_manifest, Mapping):
            prev_ref = current_manifest.get("previous_run")
            if isinstance(prev_ref, str) and prev_ref.strip():
                prior_manifest_path = Path(prev_ref).expanduser()
    else:
        resolved_prior_manifest, prior_manifest_path = load_prior_manifest(current_manifest)
    if resolved_prior_manifest is None:
        raise ValueError("No readable prior manifest found from manifest_data['previous_run'].")

    if prior_summary is None:
        prior_summary, prior_summary_path = load_prior_summary(
            resolved_prior_manifest, manifest_path=prior_manifest_path
        )
    else:
        prior_summary_path = _prior_output_path(
            resolved_prior_manifest, manifest_path=prior_manifest_path
        )
    if prior_summary is None:
        expected = str(prior_summary_path) if prior_summary_path else "<unset>"
        raise ValueError(f"No readable prior summary found at expected path: {expected}")

    config_diff = format_config_diff(current_manifest, resolved_prior_manifest)
    started = time.perf_counter()
    trace_provider = (
        provider_config.provider_name if provider_config is not None else provider_name or "openai"
    )
    resolved_model = provider_config.model_name if provider_config is not None else model_name

    requested_combination = _omitted_combination_request(combination)
    requested_prior_override = _omitted_combination_request(prior_combination)
    current_selection = select_portfolio_total(
        current_summary, _COMPARE_METRIC_COLUMNS, combination=requested_combination
    )
    current_params: dict[str, Any] | None = None
    prior_params: dict[str, Any] | None = None
    if requested_prior_override is not None:
        requested_prior_combination: str | int | None = requested_prior_override
        prior_selection = select_portfolio_total(
            prior_summary, _COMPARE_METRIC_COLUMNS, combination=requested_prior_combination
        )
        if current_selection.is_resolved and current_selection.row_index is not None:
            current_param_cols = _sweep_parameter_columns(current_summary, current_manifest)
            if current_param_cols:
                current_params = _extract_row_parameters(
                    _row_at_selection(current_summary, current_selection), current_param_cols
                )
        if prior_selection.is_resolved and prior_selection.row_index is not None:
            prior_param_cols = _sweep_parameter_columns(prior_summary, resolved_prior_manifest)
            if prior_param_cols:
                prior_params = _extract_row_parameters(
                    _row_at_selection(prior_summary, prior_selection), prior_param_cols
                )
    else:
        param_prior_selection: PortfolioTotalSelection | None = None
        if current_selection.is_resolved:
            param_prior_selection, current_params, prior_params = (
                _match_prior_selection_by_parameters(
                    current_summary,
                    current_selection,
                    prior_summary,
                    current_manifest=current_manifest,
                    prior_manifest=resolved_prior_manifest,
                )
            )
        if param_prior_selection is not None:
            prior_selection = param_prior_selection
            requested_prior_combination = (
                param_prior_selection.combination if param_prior_selection.is_resolved else None
            )
        else:
            requested_prior_combination = (
                requested_combination
                if requested_combination is not None
                else (current_selection.combination if current_selection.is_resolved else None)
            )
            prior_selection = select_portfolio_total(
                prior_summary, _COMPARE_METRIC_COLUMNS, combination=requested_prior_combination
            )

    current_withheld = current_selection.status in {"ambiguous", "missing_combination"} or (
        requested_combination is not None and not current_selection.is_resolved
    )
    prior_withheld = prior_selection.status in {"ambiguous", "missing_combination"} or (
        requested_prior_combination is not None and not prior_selection.is_resolved
    )

    if current_withheld or prior_withheld:
        reasons: list[str] = []
        if current_withheld:
            reasons.append(
                _describe_selection_issue("current", current_selection, requested_combination)
            )
        if prior_withheld:
            reasons.append(
                _describe_selection_issue("prior", prior_selection, requested_prior_combination)
            )
        if current_selection.status == "ambiguous" or prior_selection.status == "ambiguous":
            withheld_category = (
                "ambiguous_prior_combination"
                if (prior_withheld and not current_withheld)
                else "ambiguous_combination"
            )
        else:
            withheld_category = (
                "missing_prior_combination"
                if (prior_withheld and not current_withheld)
                else "missing_combination"
            )
        withheld_reason = "; ".join(reasons)
        text = _build_withheld_comparison_text(
            reasons=reasons,
            current_summary=current_summary,
            prior_summary=prior_summary,
            current_selection=current_selection,
            prior_selection=prior_selection,
            current_manifest=current_manifest,
            prior_manifest=resolved_prior_manifest,
        )
        resolved_current_combo = (
            current_selection.combination
            if current_selection.is_resolved
            else (
                str(requested_combination).strip() or None
                if requested_combination is not None
                else None
            )
        )
        resolved_prior_combo = (
            prior_selection.combination
            if prior_selection.is_resolved
            else (
                str(requested_prior_combination).strip() or None
                if requested_prior_combination is not None
                else None
            )
        )
        payload = CompareRunsPayload(
            config_diff=config_diff,
            metric_catalog_a={},
            metric_catalog_b={},
            prompt="",
            questions=questions,
            prior_manifest_path=str(prior_manifest_path) if prior_manifest_path else None,
            prior_summary_path=str(prior_summary_path) if prior_summary_path else None,
            status="withheld",
            error_category=withheld_category,
            combination=resolved_current_combo,
            prior_combination=resolved_prior_combo,
            withheld_reason=withheld_reason,
        )
        extra_fields: dict[str, Any] = {
            "prior_manifest_path": str(prior_manifest_path) if prior_manifest_path else None,
            "withheld_reason": withheld_reason,
        }
        if resolved_current_combo is not None:
            extra_fields["combination"] = resolved_current_combo
        if resolved_prior_combo is not None:
            extra_fields["prior_combination"] = resolved_prior_combo
        try:
            record_fleet_event(
                FleetContext(
                    operation="run-comparison",
                    run_id=str((current_manifest or {}).get("run_name") or uuid4().hex),
                    provider=trace_provider,
                    model=resolved_model,
                    trace_id=None,
                    trace_url=None,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    status="withheld" if os.getenv("LANGSMITH_API_KEY") else "no_secret",
                    error_category=withheld_category,
                    config_hash=config_fingerprint(current_manifest),
                    seed=(
                        (current_manifest or {}).get("seed")
                        if isinstance(current_manifest, Mapping)
                        else None
                    ),
                    metric_delta=None,
                    dashboard_surface="results-comparison",
                    prompt_hash=None,
                    output_hash=hash_reference(text),
                    artifact_ref=str(prior_summary_path) if prior_summary_path else None,
                    validation_status="withheld",
                    extra=extra_fields,
                )
            )
        except Exception:
            logger.warning("Failed to record run-comparison fleet event", exc_info=True)
        return text, None, payload

    resolved_current_combo = (
        current_selection.combination if current_selection.is_resolved else None
    )
    resolved_prior_combo = prior_selection.combination if prior_selection.is_resolved else None
    metrics_a = build_metric_catalog(current_summary, combination=resolved_current_combo)
    metrics_b = build_metric_catalog(prior_summary, combination=resolved_prior_combo)

    item_a: dict[str, Any] = {
        "config_diff": config_diff,
        "metric_catalog": metrics_a,
        "label": "current",
    }
    item_b: dict[str, Any] = {
        "metric_catalog": metrics_b,
        "label": "prior",
    }
    if resolved_current_combo is not None:
        item_a["combination"] = resolved_current_combo
    if resolved_prior_combo is not None:
        item_b["combination"] = resolved_prior_combo
    if current_params:
        item_a["parameters"] = current_params
    if prior_params:
        item_b["parameters"] = prior_params

    prompt = build_comparison_prompt(
        item_a=item_a,
        item_b=item_b,
        questions=questions,
    )
    text = _heuristic_compare_text(
        config_diff=config_diff,
        metrics_a=metrics_a,
        metrics_b=metrics_b,
        questions=questions,
        combination=resolved_current_combo,
        prior_combination=resolved_prior_combo,
    )

    trace_url: str | None = None
    trace_id: str | None = None
    status = "success"
    error_category: str | None = None
    with langsmith_tracing_context(
        name="portable-alpha-run-comparison",
        project_name="portable-alpha-results-compare",
        tags=("results", "comparison"),
        metadata={"provider": trace_provider},
    ) as run:
        try:
            llm_text = _invoke_comparison_llm(
                prompt,
                provider_config=provider_config,
                provider_name=provider_name,
                model_name=model_name,
                api_key=api_key,
                provider_credentials=provider_credentials,
            )
            if llm_text:
                text = llm_text
        except Exception as exc:
            # Keep dashboard responsive even without llm extras/credentials.
            status = "fallback"
            error_category = type(exc).__name__
            secrets = [api_key, _default_provider_api_key(trace_provider)]
            secrets.extend((provider_credentials or {}).values())
            if provider_config is not None:
                secrets.extend(provider_config.credentials.values())
            safe_error = _sanitize_error_message(
                exc,
                secrets=sorted(
                    (s for s in secrets if isinstance(s, str) and s), key=len, reverse=True
                ),
            )
            # Tracebacks include unsanitized chained causes and must never reach this log.
            logger.warning("LLM comparison fell back (%s): %s", error_category, safe_error)

    trace_id, trace_url = resolve_trace_reference(run)

    payload = CompareRunsPayload(
        config_diff=config_diff,
        metric_catalog_a=metrics_a,
        metric_catalog_b=metrics_b,
        prompt=prompt,
        questions=questions,
        prior_manifest_path=str(prior_manifest_path) if prior_manifest_path else None,
        prior_summary_path=str(prior_summary_path) if prior_summary_path else None,
        status=status,
        error_category=error_category,
        combination=resolved_current_combo,
        prior_combination=resolved_prior_combo,
    )
    fleet_extra: dict[str, Any] = {
        "prior_manifest_path": str(prior_manifest_path) if prior_manifest_path else None
    }
    if resolved_current_combo is not None:
        fleet_extra["combination"] = resolved_current_combo
    if resolved_prior_combo is not None:
        fleet_extra["prior_combination"] = resolved_prior_combo
    try:
        record_fleet_event(
            FleetContext(
                operation="run-comparison",
                run_id=str((current_manifest or {}).get("run_name") or uuid4().hex),
                provider=trace_provider,
                model=resolved_model,
                trace_id=trace_id,
                trace_url=trace_url,
                latency_ms=int((time.perf_counter() - started) * 1000),
                status=status if os.getenv("LANGSMITH_API_KEY") else "no_secret",
                error_category=error_category,
                config_hash=config_fingerprint(current_manifest),
                seed=(
                    (current_manifest or {}).get("seed")
                    if isinstance(current_manifest, Mapping)
                    else None
                ),
                metric_delta=_largest_metric_delta(metrics_a, metrics_b),
                dashboard_surface="results-comparison",
                prompt_hash=hash_reference(prompt),
                output_hash=hash_reference(text),
                artifact_ref=str(prior_summary_path) if prior_summary_path else None,
                validation_status="fallback" if status == "fallback" else "generated",
                extra=fleet_extra,
            )
        )
    except Exception:
        logger.warning("Failed to record run-comparison fleet event", exc_info=True)
    return text, trace_url, payload


def _largest_metric_delta(
    current_metrics: Mapping[str, float], prior_metrics: Mapping[str, float]
) -> float | None:
    deltas = [
        float(current_metrics[key]) - float(prior_metrics[key])
        for key in sorted(set(current_metrics) & set(prior_metrics))
    ]
    if not deltas:
        return None
    return max(deltas, key=abs)


__all__ = [
    "CompareRunsPayload",
    "LLM_USER_PROMPT_MESSAGE_SPEC",
    "build_metric_catalog",
    "compare_runs",
    "format_config_diff",
    "load_prior_manifest",
    "load_prior_summary",
    "resolve_comparison_combination_requests",
]
