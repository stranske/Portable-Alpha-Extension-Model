"""Shared sweep parameter-point matching for reporting and LLM run comparison."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Mapping

import numpy as np
import pandas as pd

from pa_core.contracts import (
    SUMMARY_AGENT_COLUMN,
    SUMMARY_BREACH_PROB_COLUMN,
    SUMMARY_COMBINATION_COLUMN,
    SUMMARY_COMBINATION_ID_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_REQUIRED_COLUMNS,
    SUMMARY_TE_COLUMN,
    SUMMARY_TOTAL_AGENT_LABEL,
    SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
    PortfolioTotalSelection,
    list_summary_combinations,
    select_portfolio_total,
    sweep_combination_label,
)
from pa_core.share_utils import normalize_share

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

_NORMALIZED_SHARE_PARAMETERS = frozenset({"theta_extpa", "active_share", "w_beta_H", "w_alpha_H"})

_PARAMETER_MATCH_REASON_PREFIX = "sweep parameter match:"


def _format_scalar_display(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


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


def _parameter_values_match(column: str, left: Any, right: Any) -> bool:
    if _is_missing_scalar(left) or _is_missing_scalar(right):
        return False
    left_is_bool = isinstance(left, (bool, np.bool_))
    right_is_bool = isinstance(right, (bool, np.bool_))
    if left_is_bool or right_is_bool:
        return left_is_bool and right_is_bool and bool(left) == bool(right)
    if isinstance(left, (Real, np.number)) and isinstance(right, (Real, np.number)):
        left_value, right_value = float(left), float(right)
        if column in _NORMALIZED_SHARE_PARAMETERS:
            # Summary columns can hold raw inputs, while the model uses normalized shares.
            left_value = normalize_share(left_value)
            right_value = normalize_share(right_value)
        return math.isclose(left_value, right_value, rel_tol=1e-9, abs_tol=1e-12)
    return bool(left == right)


def _format_parameter_point(point: Mapping[str, Any]) -> str:
    return ", ".join(f"{key}={_format_scalar_display(point[key])}" for key in sorted(point))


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


def _manifest_effective_analysis_mode(manifest: Mapping[str, Any] | None) -> str | None:
    if not isinstance(manifest, Mapping):
        return None
    cli_args = manifest.get("cli_args")
    # The CLI records overrides separately from the original config snapshot.
    raw_cli_mode = cli_args.get("mode") if isinstance(cli_args, Mapping) else None
    cli_mode = raw_cli_mode.strip() if isinstance(raw_cli_mode, str) else None
    if cli_mode:
        return cli_mode
    config = manifest.get("config")
    cfg = config if isinstance(config, Mapping) else {}
    raw_cfg_mode = cfg.get("analysis_mode")
    if not (isinstance(raw_cfg_mode, str) and raw_cfg_mode.strip()):
        raw_cfg_mode = cfg.get("Analysis mode")
    cfg_mode = raw_cfg_mode.strip() if isinstance(raw_cfg_mode, str) else None
    return cfg_mode or None


def _cli_forces_single_run(manifest: Mapping[str, Any] | None) -> bool:
    """Return whether CLI flags or effective mode routed this run to single-run mode."""
    if not isinstance(manifest, Mapping):
        return False
    cli_args = manifest.get("cli_args")
    if not isinstance(cli_args, Mapping):
        return False
    # `--sensitivity` always routes the CLI through single-run mode, never a sweep.
    if bool(cli_args.get("sensitivity")):
        return True
    effective_mode = _manifest_effective_analysis_mode(manifest)
    return effective_mode is not None and effective_mode not in _ANALYSIS_MODE_SWEEP_PARAMETERS


def _manifest_sweep_parameter_keys(manifest: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not isinstance(manifest, Mapping):
        return ()
    if _cli_forces_single_run(manifest):
        return ()
    config = manifest.get("config")
    cfg = config if isinstance(config, Mapping) else {}
    sweep_cfg = cfg.get("sweep")
    if isinstance(sweep_cfg, Mapping):
        params = sweep_cfg.get("parameters")
        if isinstance(params, Mapping) and params:
            return tuple(sorted(str(key) for key in params))

    analysis_mode = _manifest_effective_analysis_mode(manifest)
    if analysis_mode is not None and analysis_mode in _ANALYSIS_MODE_SWEEP_PARAMETERS:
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
        elif not _parameter_values_match(column, grouped_values[label], value):
            return False
    return bool(grouped_values)


def resolve_sweep_parameter_axes(
    summary_df: pd.DataFrame,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(present_param_cols, missing_declared_cols)`` for a sweep Summary."""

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


def sweep_parameter_columns(
    summary_df: pd.DataFrame,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    present, _ = resolve_sweep_parameter_axes(summary_df, manifest)
    return present


def extract_row_parameters(
    row: pd.Series,
    param_cols: tuple[str, ...],
) -> dict[str, Any]:
    return {col: _normalize_parameter_scalar(row[col]) for col in param_cols}


def parameter_point_key(params: Mapping[str, Any]) -> tuple[Any, ...]:
    return tuple(
        (col, isinstance(params[col], (bool, np.bool_)), params[col]) for col in sorted(params)
    )


_PriorParameterAgentKey = tuple[str | None, tuple[tuple[str, bool, Any], ...]]


def _parameter_point_key_matches_params(
    point_key: tuple[tuple[str, bool, Any], ...],
    params: Mapping[str, Any],
    param_cols: tuple[str, ...],
) -> bool:
    if len(point_key) != len(param_cols):
        return False
    keyed = {col: (is_bool, value) for col, is_bool, value in point_key}
    for col in param_cols:
        if col not in keyed:
            return False
        is_bool, keyed_val = keyed[col]
        param_is_bool = isinstance(params[col], (bool, np.bool_))
        if is_bool != param_is_bool:
            return False
        if not _parameter_values_match(col, params[col], keyed_val):
            return False
    return True


def _manifest_nonempty_sweep_without_resolved_axes(
    summary: pd.DataFrame,
    manifest: Mapping[str, Any] | None,
) -> bool:
    if not isinstance(manifest, Mapping):
        return False
    if _cli_forces_single_run(manifest):
        return False
    cfg = manifest.get("config")
    if not isinstance(cfg, Mapping):
        return False
    sweep_cfg = cfg.get("sweep")
    if not isinstance(sweep_cfg, Mapping) or not sweep_cfg:
        return False
    present, _ = resolve_sweep_parameter_axes(summary, manifest)
    return not present


def _prior_rows_matching_params_from_index(
    prior_index: dict[_PriorParameterAgentKey, list[pd.Series]],
    *,
    agent_norm: str | None,
    params: Mapping[str, Any],
    param_cols: tuple[str, ...],
) -> list[pd.Series]:
    matches: list[pd.Series] = []
    for (idx_agent, idx_point_key), rows in prior_index.items():
        if idx_agent != agent_norm:
            continue
        if _parameter_point_key_matches_params(idx_point_key, params, param_cols):
            matches.extend(rows)
    return matches


def _preferred_match_index(
    matches: list[pd.Series], params: Mapping[str, Any], param_cols: tuple[str, ...]
) -> int | None:
    """Choose a sole effective match or a sole exact raw match within an effective tie."""
    if not matches:
        return None
    if len(matches) == 1:
        return 0
    point_key = parameter_point_key({col: params[col] for col in param_cols})
    exact = [
        index
        for index, row in enumerate(matches)
        if parameter_point_key(extract_row_parameters(row, param_cols)) == point_key
    ]
    return exact[0] if len(exact) == 1 else None


def prior_rows_share_parameter_point(
    prior_summary: pd.DataFrame,
    param_cols: tuple[str, ...],
    params: Mapping[str, Any],
) -> bool:
    """Return whether multiple prior rows match without a unique exact raw point."""

    if not param_cols:
        return False
    matches = [
        row
        for _, row in prior_summary.iterrows()
        if all(_parameter_values_match(col, params[col], row[col]) for col in param_cols)
    ]
    return len(matches) > 1 and _preferred_match_index(matches, params, param_cols) is None


def sweep_parameter_alignment_blocked(
    current_summary: pd.DataFrame,
    prior_summary: pd.DataFrame,
    *,
    current_manifest: Mapping[str, Any] | None = None,
    prior_manifest: Mapping[str, Any] | None = None,
) -> bool:
    """Whether parameter-aware alignment is active but must not emit row pairs."""

    current_param_cols, current_missing_axes = resolve_sweep_parameter_axes(
        current_summary, current_manifest
    )
    prior_param_cols, prior_missing_axes = resolve_sweep_parameter_axes(
        prior_summary, prior_manifest
    )
    if (
        not current_param_cols
        and not prior_param_cols
        and not current_missing_axes
        and not prior_missing_axes
    ):
        if _manifest_nonempty_sweep_without_resolved_axes(
            current_summary, current_manifest
        ) or _manifest_nonempty_sweep_without_resolved_axes(prior_summary, prior_manifest):
            return True
        return False
    if current_missing_axes or prior_missing_axes:
        return True
    if not current_param_cols and prior_param_cols:
        return True
    if current_param_cols != prior_param_cols:
        return True
    return False


def build_prior_parameter_agent_index(
    prior_summary: pd.DataFrame,
    param_cols: tuple[str, ...],
) -> dict[_PriorParameterAgentKey, list[pd.Series]]:
    """Index prior summary rows by normalized agent and parameter point."""

    index: dict[_PriorParameterAgentKey, list[pd.Series]] = {}
    if not param_cols:
        return index
    for _, row in prior_summary.iterrows():
        agent_norm: str | None = None
        if SUMMARY_AGENT_COLUMN in row.index:
            agent_norm = str(row[SUMMARY_AGENT_COLUMN]).strip().lower()
        row_params = extract_row_parameters(row, param_cols)
        if any(row_params[col] is None for col in param_cols):
            continue
        key: _PriorParameterAgentKey = (agent_norm, parameter_point_key(row_params))
        index.setdefault(key, []).append(row)
    return index


def find_unique_prior_row(
    prior_summary: pd.DataFrame,
    *,
    param_cols: tuple[str, ...],
    params: Mapping[str, Any],
    agent: str | None,
    prior_index: dict[_PriorParameterAgentKey, list[pd.Series]] | None = None,
) -> pd.Series | None:
    """Return the unambiguous prior row matching ``params`` and ``agent``, else ``None``."""

    agent_norm = agent.strip().lower() if isinstance(agent, str) else None
    if prior_index is not None:
        matches = _prior_rows_matching_params_from_index(
            prior_index,
            agent_norm=agent_norm,
            params=params,
            param_cols=param_cols,
        )
    else:
        matches = []
        for _, row in prior_summary.iterrows():
            if agent_norm is not None and SUMMARY_AGENT_COLUMN in row.index:
                row_agent = str(row[SUMMARY_AGENT_COLUMN]).strip().lower()
                if row_agent != agent_norm:
                    continue
            if all(_parameter_values_match(col, params[col], row[col]) for col in param_cols):
                matches.append(row)
    preferred = _preferred_match_index(matches, params, param_cols)
    return matches[preferred] if preferred is not None else None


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


def match_prior_selection_by_parameters(
    current_summary: pd.DataFrame,
    current_selection: PortfolioTotalSelection,
    prior_summary: pd.DataFrame,
    *,
    current_manifest: Mapping[str, Any] | None = None,
    prior_manifest: Mapping[str, Any] | None = None,
) -> tuple[PortfolioTotalSelection | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Match a resolved current sweep selection to ``prior_summary`` by parameter point."""

    current_param_cols, current_missing_axes = resolve_sweep_parameter_axes(
        current_summary, current_manifest
    )
    prior_param_cols, prior_missing_axes = resolve_sweep_parameter_axes(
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
        extract_row_parameters(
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
            _parameter_values_match(col, current_params[col], prior_row[col])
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

    preferred = _preferred_match_index(
        [prior_totals.iloc[pos] for pos in matched_positions], current_params, current_param_cols
    )
    if preferred is None:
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

    matched_pos = matched_positions[preferred]
    matched_row = prior_totals.iloc[matched_pos]
    matched_label = (
        str(prior_labels.iloc[matched_pos])
        if prior_labels is not None and prior_labels.iloc[matched_pos] is not None
        else None
    )
    prior_selection = select_portfolio_total(
        prior_summary, _COMPARE_METRIC_COLUMNS, combination=matched_label
    )
    prior_params = extract_row_parameters(matched_row, prior_param_cols)
    return prior_selection, current_params, prior_params
