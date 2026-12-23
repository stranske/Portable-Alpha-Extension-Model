from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Pattern, Sequence, TypedDict

import pandas as pd

# Run directory layout (created when --log-json is enabled)
RUNS_DIR_NAME = "runs"
RUN_ID_PATTERN = re.compile(r"^\d{8}T\d{6}Z$")
RUN_LOG_FILENAME = "run.log"
RUN_END_FILENAME = "run_end.json"
RUN_END_MANIFEST_PATH_KEY = "manifest_path"
RUN_DIRECTORY_REQUIRED_FILES: Sequence[str] = (RUN_LOG_FILENAME,)
RUN_DIRECTORY_OPTIONAL_FILES: Sequence[str] = (RUN_END_FILENAME,)


# Explicit run directory contract for dashboard and validation usage.
@dataclass(frozen=True)
class RunDirectoryContract:
    runs_dir_name: str
    run_id_pattern: Pattern[str]
    required_files: Sequence[str]
    optional_files: Sequence[str]


RUN_DIRECTORY_CONTRACT = RunDirectoryContract(
    runs_dir_name=RUNS_DIR_NAME,
    run_id_pattern=RUN_ID_PATTERN,
    required_files=RUN_DIRECTORY_REQUIRED_FILES,
    optional_files=RUN_DIRECTORY_OPTIONAL_FILES,
)

# Manifest contract
MANIFEST_FORMAT = "json"
MANIFEST_FILENAME = "manifest.json"
MANIFEST_REQUIRED_FIELDS: Sequence[str] = (
    "git_commit",
    "timestamp",
    "seed",
    "config",
    "data_files",
    "cli_args",
)
MANIFEST_OPTIONAL_FIELDS: Sequence[str] = (
    "config_hash",
    "backend",
    "run_log",
    "previous_run",
    "run_timing",
    "substream_ids",
    "warnings",
    "cost",
    "data_quality",
    "artifact_paths",
)

# Unified run-record envelope (run.json) — ties manifest.json, run_end.json and
# the optional bundle.json together and is the single place where captured
# run-level ``warnings`` and the ``cost`` stub are surfaced for automation.
RUN_RECORD_FILENAME = "run.json"
# Each captured warning is normalised to this four-key shape.
RUN_RECORD_WARNING_FIELDS: Sequence[str] = ("code", "severity", "message", "context")


@dataclass(frozen=True)
class ManifestContract:
    filename: str
    format: str
    run_end_manifest_key: str
    required_fields: Sequence[str]
    optional_fields: Sequence[str]


MANIFEST_CONTRACT = ManifestContract(
    filename=MANIFEST_FILENAME,
    format=MANIFEST_FORMAT,
    run_end_manifest_key=RUN_END_MANIFEST_PATH_KEY,
    required_fields=MANIFEST_REQUIRED_FIELDS,
    optional_fields=MANIFEST_OPTIONAL_FIELDS,
)

# Summary contract
SUMMARY_SHEET_NAME = "Summary"
ALL_RETURNS_SHEET_NAME = "AllReturns"
DEFAULT_OUTPUT_FILENAME = "Outputs.xlsx"

SUMMARY_AGENT_COLUMN = "Agent"
SUMMARY_ANN_RETURN_COLUMN = "terminal_AnnReturn"
SUMMARY_ANN_RETURN_P50_COLUMN = "terminal_AnnReturn_P50"
SUMMARY_ANN_RETURN_P10_COLUMN = "terminal_AnnReturn_P10"
SUMMARY_ANN_RETURN_P90_COLUMN = "terminal_AnnReturn_P90"
SUMMARY_EXCESS_RETURN_COLUMN = "terminal_ExcessReturn"
SUMMARY_ANN_VOL_COLUMN = "monthly_AnnVol"
SUMMARY_VAR_COLUMN = "monthly_VaR"
SUMMARY_TE_COLUMN = "monthly_TE"
SUMMARY_TE_PER_PATH_COLUMN = "monthly_TE_PerPath"
SUMMARY_TRACKING_ERROR_LEGACY_COLUMN = "TrackingErr"
SUMMARY_CVAR_COLUMN = "monthly_CVaR"
SUMMARY_CVAR_SE_COLUMN = "monthly_CVaR_SE"
SUMMARY_CVAR_CI95_LOW_COLUMN = "monthly_CVaR_CI95_Low"
SUMMARY_CVAR_CI95_HIGH_COLUMN = "monthly_CVaR_CI95_High"
SUMMARY_CVAR_TERMINAL_COLUMN = "terminal_CVaR"
SUMMARY_TERMINAL_CVAR_SE_COLUMN = "terminal_CVaR_SE"
SUMMARY_TERMINAL_CVAR_CI95_LOW_COLUMN = "terminal_CVaR_CI95_Low"
SUMMARY_TERMINAL_CVAR_CI95_HIGH_COLUMN = "terminal_CVaR_CI95_High"
SUMMARY_TERMINAL_CVAR_HALF_SAMPLE_DELTA_COLUMN = "terminal_CVaR_HalfSampleDelta"
SUMMARY_BREACH_PROB_COLUMN = "monthly_BreachProb"
SUMMARY_MAX_DD_COLUMN = "monthly_MaxDD"
SUMMARY_TIME_UNDER_WATER_COLUMN = "monthly_TimeUnderWater"
SUMMARY_BREACH_COUNT_COLUMN = "monthly_BreachCountPath0"
SUMMARY_SHORTFALL_PROB_COLUMN = "terminal_ShortfallProb"

SUMMARY_REQUIRED_COLUMNS: Sequence[str] = (
    SUMMARY_AGENT_COLUMN,
    SUMMARY_ANN_RETURN_COLUMN,
    SUMMARY_ANN_RETURN_P50_COLUMN,
    SUMMARY_ANN_RETURN_P10_COLUMN,
    SUMMARY_ANN_RETURN_P90_COLUMN,
    SUMMARY_EXCESS_RETURN_COLUMN,
    SUMMARY_ANN_VOL_COLUMN,
    SUMMARY_VAR_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_CVAR_SE_COLUMN,
    SUMMARY_CVAR_CI95_LOW_COLUMN,
    SUMMARY_CVAR_CI95_HIGH_COLUMN,
    SUMMARY_CVAR_TERMINAL_COLUMN,
    SUMMARY_TERMINAL_CVAR_SE_COLUMN,
    SUMMARY_TERMINAL_CVAR_CI95_LOW_COLUMN,
    SUMMARY_TERMINAL_CVAR_CI95_HIGH_COLUMN,
    SUMMARY_TERMINAL_CVAR_HALF_SAMPLE_DELTA_COLUMN,
    SUMMARY_MAX_DD_COLUMN,
    SUMMARY_TIME_UNDER_WATER_COLUMN,
    SUMMARY_BREACH_PROB_COLUMN,
    SUMMARY_BREACH_COUNT_COLUMN,
    SUMMARY_SHORTFALL_PROB_COLUMN,
    SUMMARY_TE_COLUMN,
    SUMMARY_TE_PER_PATH_COLUMN,
)
SUMMARY_NUMERIC_COLUMNS: Sequence[str] = tuple(
    col for col in SUMMARY_REQUIRED_COLUMNS if col != SUMMARY_AGENT_COLUMN
)
SUMMARY_COLUMN_TYPES: Mapping[str, str] = {
    SUMMARY_AGENT_COLUMN: "string",
    SUMMARY_ANN_RETURN_COLUMN: "number",
    SUMMARY_ANN_RETURN_P50_COLUMN: "number",
    SUMMARY_ANN_RETURN_P10_COLUMN: "number",
    SUMMARY_ANN_RETURN_P90_COLUMN: "number",
    SUMMARY_EXCESS_RETURN_COLUMN: "number",
    SUMMARY_ANN_VOL_COLUMN: "number",
    SUMMARY_VAR_COLUMN: "number",
    SUMMARY_CVAR_COLUMN: "number",
    SUMMARY_CVAR_SE_COLUMN: "number",
    SUMMARY_CVAR_CI95_LOW_COLUMN: "number",
    SUMMARY_CVAR_CI95_HIGH_COLUMN: "number",
    SUMMARY_CVAR_TERMINAL_COLUMN: "number",
    SUMMARY_TERMINAL_CVAR_SE_COLUMN: "number",
    SUMMARY_TERMINAL_CVAR_CI95_LOW_COLUMN: "number",
    SUMMARY_TERMINAL_CVAR_CI95_HIGH_COLUMN: "number",
    SUMMARY_TERMINAL_CVAR_HALF_SAMPLE_DELTA_COLUMN: "number",
    SUMMARY_MAX_DD_COLUMN: "number",
    SUMMARY_TIME_UNDER_WATER_COLUMN: "number",
    SUMMARY_BREACH_PROB_COLUMN: "number",
    SUMMARY_BREACH_COUNT_COLUMN: "number",
    SUMMARY_SHORTFALL_PROB_COLUMN: "number",
    SUMMARY_TE_COLUMN: "number",
    SUMMARY_TE_PER_PATH_COLUMN: "number",
}


class RunDirectoryPaths(TypedDict):
    run_id: str
    path: Path
    log_path: Path
    run_end_path: Path


class ManifestPayload(TypedDict, total=False):
    git_commit: str
    timestamp: str
    seed: int | None
    config: Mapping[str, Any]
    data_files: Mapping[str, str]
    cli_args: Mapping[str, Any]
    config_hash: str | None
    backend: str | None
    run_log: str | None
    previous_run: str | None
    run_timing: Mapping[str, Any] | None
    warnings: list[Mapping[str, Any]]
    cost: Mapping[str, Any] | None
    data_quality: Mapping[str, Any] | None
    artifact_paths: Mapping[str, str] | None


@dataclass(frozen=True)
class RunDirectoryLayout:
    run_id: str
    path: Path
    log_path: Path
    run_end_path: Path


@dataclass(frozen=True)
class SummaryContract:
    sheet_name: str
    all_returns_sheet_name: str
    default_output_filename: str
    required_columns: Sequence[str]
    numeric_columns: Sequence[str]
    column_types: Mapping[str, str]
    agent_column: str
    te_column: str
    tracking_error_legacy_column: str
    cvar_column: str
    breach_prob_column: str


SUMMARY_CONTRACT = SummaryContract(
    sheet_name=SUMMARY_SHEET_NAME,
    all_returns_sheet_name=ALL_RETURNS_SHEET_NAME,
    default_output_filename=DEFAULT_OUTPUT_FILENAME,
    required_columns=SUMMARY_REQUIRED_COLUMNS,
    numeric_columns=SUMMARY_NUMERIC_COLUMNS,
    column_types=SUMMARY_COLUMN_TYPES,
    agent_column=SUMMARY_AGENT_COLUMN,
    te_column=SUMMARY_TE_COLUMN,
    tracking_error_legacy_column=SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
    cvar_column=SUMMARY_CVAR_COLUMN,
    breach_prob_column=SUMMARY_BREACH_PROB_COLUMN,
)


def run_directory_layout(path: str | Path) -> RunDirectoryLayout:
    run_path = Path(path)
    return RunDirectoryLayout(
        run_id=run_path.name,
        path=run_path,
        log_path=run_path / RUN_LOG_FILENAME,
        run_end_path=run_path / RUN_END_FILENAME,
    )


def run_directory_paths(path: str | Path) -> RunDirectoryPaths:
    layout = run_directory_layout(path)
    return RunDirectoryPaths(
        run_id=layout.run_id,
        path=layout.path,
        log_path=layout.log_path,
        run_end_path=layout.run_end_path,
    )


def is_valid_run_id(run_id: str) -> bool:
    return bool(RUN_ID_PATTERN.match(run_id))


def validate_run_directory(path: str | Path) -> bool:
    run_path = Path(path)
    if not run_path.exists() or not run_path.is_dir():
        return False
    if not is_valid_run_id(run_path.name):
        return False
    layout = run_directory_layout(run_path)
    for filename in RUN_DIRECTORY_REQUIRED_FILES:
        if not (run_path / filename).is_file():
            return False
    if layout.log_path.exists() and not layout.log_path.is_file():
        return False
    if layout.run_end_path.exists() and not layout.run_end_path.is_file():
        return False
    return True


def manifest_path_for_output(output_path: str | Path) -> Path:
    return Path(output_path).with_name(MANIFEST_FILENAME)


def manifest_path_from_run_end(run_end_path: str | Path) -> Path | None:
    path = Path(run_end_path)
    if not path.exists() or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    manifest_path = payload.get(RUN_END_MANIFEST_PATH_KEY)
    if not isinstance(manifest_path, str) or not manifest_path:
        return None
    return Path(manifest_path)


def validate_manifest_payload(payload: Mapping[str, Any]) -> bool:
    return all(key in payload for key in MANIFEST_REQUIRED_FIELDS)


def validate_summary_frame(summary_df: pd.DataFrame) -> bool:
    if not all(col in summary_df.columns for col in SUMMARY_REQUIRED_COLUMNS):
        return False
    for col, expected in SUMMARY_COLUMN_TYPES.items():
        if col not in summary_df.columns:
            return False
        if expected == "string":
            if not pd.api.types.is_string_dtype(summary_df[col]):
                return False
        elif expected == "number":
            if not pd.api.types.is_numeric_dtype(summary_df[col]):
                return False
        else:
            return False
    return True


SUMMARY_TOTAL_AGENT_LABEL = "Total"
SUMMARY_COMBINATION_COLUMN = "Combination"
SUMMARY_COMBINATION_ID_COLUMN = "combination_id"


@dataclass(frozen=True)
class PortfolioTotalSelection:
    """Resolved portfolio Total row and combination identity for a Summary frame."""

    status: str
    combination: str | None
    available_combinations: tuple[str, ...]
    metrics: dict[str, float]
    row_index: Any | None = None
    reason: str | None = None

    @property
    def is_resolved(self) -> bool:
        return self.status == "selected"


def sweep_combination_label(combination_id: Any) -> str:
    """Return the canonical Summary ``Combination`` label for a sweep point."""

    if isinstance(combination_id, float) and combination_id.is_integer():
        combination_id = int(combination_id)
    text = str(combination_id).strip()
    if text.startswith("Run") and len(text) > 3:
        return text
    return f"Run{text}"


def _natural_sort_key(label: str) -> tuple[tuple[int, int | str], ...]:
    parts = re.split(r"(\d+)", label)
    return tuple((0, int(part)) if part.isdigit() else (1, part.lower()) for part in parts if part)


def _normalize_combination_label(value: Any, *, from_combination_id: bool = False) -> str | None:
    if value is None or pd.isna(value):
        return None
    if from_combination_id:
        if isinstance(value, bool):
            return str(value)
        if isinstance(value, int):
            return sweep_combination_label(value)
        if isinstance(value, float):
            return sweep_combination_label(int(value) if value.is_integer() else value)
        text = str(value).strip()
        if not text:
            return None
        return sweep_combination_label(text) if text.isdigit() else text
    text = str(value).strip()
    return text or None


def _summary_combination_series(summary_df: pd.DataFrame) -> tuple[pd.Series | None, bool]:
    if SUMMARY_COMBINATION_COLUMN in summary_df.columns:
        return (
            summary_df[SUMMARY_COMBINATION_COLUMN].map(
                lambda value: _normalize_combination_label(value, from_combination_id=False)
            ),
            False,
        )
    if SUMMARY_COMBINATION_ID_COLUMN in summary_df.columns:
        return (
            summary_df[SUMMARY_COMBINATION_ID_COLUMN].map(
                lambda value: _normalize_combination_label(value, from_combination_id=True)
            ),
            True,
        )
    return None, False


def _normalize_requested_combination(combination: str | int | None) -> str | None:
    if combination is None:
        return None
    if isinstance(combination, bool):
        return str(combination)
    if isinstance(combination, int):
        return str(combination)
    if isinstance(combination, float) and combination.is_integer():
        return str(int(combination))
    text = str(combination).strip()
    return text or None


def _match_combination_mask(
    labels: pd.Series,
    combination: str | int | None,
    *,
    requested: str,
    used_combination_id: bool,
) -> tuple[pd.Series, str]:
    mask = labels == requested
    if mask.any():
        return mask, requested
    if (isinstance(combination, int) and not isinstance(combination, bool)) or (
        used_combination_id and requested.isdigit()
    ):
        alt = sweep_combination_label(requested)
        alt_mask = labels == alt
        if alt_mask.any():
            return alt_mask, alt
    return mask, requested


def list_summary_combinations(summary_df: pd.DataFrame) -> tuple[str, ...]:
    """Return canonical combination labels that have a Total row in ``summary_df``."""

    if not isinstance(summary_df, pd.DataFrame) or SUMMARY_AGENT_COLUMN not in summary_df.columns:
        return ()
    agent = summary_df[SUMMARY_AGENT_COLUMN].astype(str).str.strip().str.lower()
    total_rows = summary_df[agent == SUMMARY_TOTAL_AGENT_LABEL.lower()]
    if total_rows.empty:
        return ()
    labels, _ = _summary_combination_series(total_rows)
    if labels is None:
        return ()
    unique_labels = {str(label) for label in labels.tolist() if label is not None}
    return tuple(sorted(unique_labels, key=_natural_sort_key))


def filter_summary_combination(
    summary_df: pd.DataFrame, combination: str | int | None
) -> pd.DataFrame:
    """Return rows belonging to ``combination`` with a normalized index."""

    if not isinstance(summary_df, pd.DataFrame):
        return summary_df
    requested = _normalize_requested_combination(combination)
    if requested is None:
        return summary_df.copy()
    labels, used_id_col = _summary_combination_series(summary_df)
    if labels is None:
        return summary_df.iloc[0:0].copy()
    mask, _ = _match_combination_mask(
        labels, combination, requested=requested, used_combination_id=used_id_col
    )
    return summary_df.loc[mask].reset_index(drop=True)


def _extract_row_metrics(
    summary_df: pd.DataFrame, total_row: pd.Series, columns: Sequence[str]
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for column in columns:
        if column not in summary_df.columns:
            continue
        value = pd.to_numeric(pd.Series([total_row[column]]), errors="coerce").iloc[0]
        if pd.isna(value):
            continue
        metrics[column] = float(value)
    return metrics


def select_portfolio_total(
    summary_df: pd.DataFrame,
    columns: Sequence[str] = (),
    *,
    combination: str | int | None = None,
) -> PortfolioTotalSelection:
    """Resolve one portfolio ``Agent == "Total"`` row and extract its metrics.

    Sleeve rows and distinct sweep combinations are never averaged, and a
    multi-Total Summary never silently falls back to the first Total row when
    the requested combination is missing or ambiguous.
    """

    requested = _normalize_requested_combination(combination)
    if not isinstance(summary_df, pd.DataFrame) or SUMMARY_AGENT_COLUMN not in summary_df.columns:
        return PortfolioTotalSelection(
            status="missing_total",
            combination=requested,
            available_combinations=(),
            metrics={},
            reason="Summary does not contain an Agent column.",
        )

    agent = summary_df[SUMMARY_AGENT_COLUMN].astype(str).str.strip().str.lower()
    total_rows = summary_df[agent == SUMMARY_TOTAL_AGENT_LABEL.lower()]
    if total_rows.empty:
        return PortfolioTotalSelection(
            status="missing_total",
            combination=requested,
            available_combinations=(),
            metrics={},
            reason="Summary does not contain a Total row.",
        )

    labels, used_id_col = _summary_combination_series(total_rows)
    available = (
        tuple(
            sorted(
                {str(label) for label in labels.tolist() if label is not None},
                key=_natural_sort_key,
            )
        )
        if labels is not None
        else ()
    )

    if requested is None:
        if len(total_rows) == 1:
            resolved_combo = (
                str(labels.iloc[0])
                if labels is not None and labels.iloc[0] is not None
                else None
            )
            total_row = total_rows.iloc[0]
            return PortfolioTotalSelection(
                status="selected",
                combination=resolved_combo,
                available_combinations=available,
                metrics=_extract_row_metrics(summary_df, total_row, columns),
                row_index=total_rows.index[0],
            )
        if available:
            reason = (
                f"Multiple Total rows found ({', '.join(available)}); "
                "select a specific combination."
            )
        else:
            reason = (
                "Multiple Total rows found without combination identifiers; "
                "cannot resolve a single portfolio Total."
            )
        return PortfolioTotalSelection(
            status="ambiguous",
            combination=None,
            available_combinations=available,
            metrics={},
            reason=reason,
        )

    if labels is None:
        return PortfolioTotalSelection(
            status="missing_combination",
            combination=requested,
            available_combinations=(),
            metrics={},
            reason=(
                f"Combination '{requested}' was requested, but Summary has no "
                "combination identifiers."
            ),
        )

    mask, matched_label = _match_combination_mask(
        labels, combination, requested=requested, used_combination_id=used_id_col
    )
    matched_rows = total_rows[mask]
    if matched_rows.empty:
        available_text = (
            f" Available combinations: {', '.join(available)}."
            if available
            else " No combination labels are available."
        )
        return PortfolioTotalSelection(
            status="missing_combination",
            combination=requested,
            available_combinations=available,
            metrics={},
            reason=f"Combination '{requested}' not found in Summary.{available_text}",
        )
    if len(matched_rows) > 1:
        return PortfolioTotalSelection(
            status="ambiguous",
            combination=matched_label,
            available_combinations=available,
            metrics={},
            reason=(
                f"Multiple Total rows match combination '{matched_label}'; "
                "cannot resolve a single portfolio Total."
            ),
        )

    total_row = matched_rows.iloc[0]
    return PortfolioTotalSelection(
        status="selected",
        combination=matched_label,
        available_combinations=available,
        metrics=_extract_row_metrics(summary_df, total_row, columns),
        row_index=matched_rows.index[0],
    )


def select_portfolio_total_metrics(
    summary_df: pd.DataFrame,
    columns: Sequence[str],
    *,
    combination: str | int | None = None,
) -> dict[str, float]:
    """Return portfolio metrics read strictly from the resolved ``Agent == "Total"`` row.

    Sleeve rows and sweep combinations are never averaged: TE, CVaR, and breach
    probability are not additive across sleeves or sweep points. When the Agent
    column or Total row is absent, the selection is ambiguous or missing, or a
    requested column has no numeric Total value, that metric is omitted so
    callers can render it as unavailable.
    """

    return select_portfolio_total(summary_df, columns, combination=combination).metrics
