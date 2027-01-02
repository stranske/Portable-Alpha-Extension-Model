"""Results page showing simulation outputs and plots."""

from __future__ import annotations

import inspect
import json
import logging
import os
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd
import streamlit as st

from dashboard.app import (
    _DEF_XLSX,
    PLOTS,
    _get_plot_fn,
    apply_theme,
    load_results_workbook,
    render_settings_sidebar,
)
from dashboard.browser_exports import render_async_export_button, render_png_download
from dashboard.components.comparison_llm import render_comparison_llm_panel
from dashboard.components.explain_results import (
    _payload_fingerprint,
    render_explain_results_panel,
)
from dashboard.glossary import tooltip
from dashboard.utils import RESULTS_EMPTY_STATE_MESSAGE, current_results_path
from pa_core.contracts import (
    SUMMARY_ANN_RETURN_COLUMN,
    SUMMARY_BREACH_PROB_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_SHEET_NAME,
    SUMMARY_TE_COLUMN,
    SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
    list_summary_combinations,
    manifest_path_for_output,
    select_portfolio_total,
    validate_manifest_payload,
)
from pa_core.llm.compare_runs import (
    load_prior_manifest,
    load_prior_summary,
    resolve_comparison_combination_requests,
)
from pa_core.manifest import resolve_prior_output_path
from pa_core.reporting.run_diff import build_run_diff

logger = logging.getLogger(__name__)

_COMPARE_WITH_NONE_LABEL = "None"
_COMPARE_WITH_SESSION_PREFIX = "results_compare_with_manifest"
_COMPARE_WITH_OPTIONS_CACHE_PREFIX = "results_compare_with_options_cache_v2"
_COMPARE_WITH_DISCOVERY_CACHE_VERSION = 2
_MAX_DISCOVERY_DIRS = 256
_IGNORED_DISCOVERY_DIRS = frozenset(
    {
        "__pycache__",
        "node_modules",
        "venv",
        "env",
        "build",
        "dist",
        "site-packages",
    }
)


@dataclass(frozen=True)
class _PreviousRunAvailability:
    available: bool
    prior_manifest_path: Path | None
    message: str | None
    prior_manifest: dict | None = None
    prior_summary: pd.DataFrame | None = None


@dataclass(frozen=True)
class _EarlierRunOption:
    manifest_path: Path
    label: str
    sort_instant: datetime


@dataclass(frozen=True)
class _ChosenPriorRun:
    manifest_path: Path | None
    manifest: dict | None
    summary: pd.DataFrame | None


def _prior_output_path(prior_manifest: dict | None, prior_manifest_path: Path) -> Path | None:
    return resolve_prior_output_path(prior_manifest, manifest_path=prior_manifest_path)


def _load_readable_manifest(manifest_path: Path) -> dict | None:
    try:
        if not manifest_path.is_file():
            return None
        loaded = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(loaded, dict) or not validate_manifest_payload(loaded):
        return None
    return loaded


def _manifest_instant(manifest: dict, manifest_path: Path) -> datetime:
    timestamp = manifest.get("timestamp")
    if isinstance(timestamp, str) and timestamp.strip():
        try:
            instant = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if instant.tzinfo is None:
                instant = instant.replace(tzinfo=timezone.utc)
            else:
                instant = instant.astimezone(timezone.utc)
            return instant
        except ValueError:
            pass
    return datetime.fromtimestamp(manifest_path.stat().st_mtime, tz=timezone.utc)


def _format_manifest_run_date(instant: datetime) -> str:
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    return instant.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _manifest_output_basename(manifest: dict, manifest_path: Path) -> str:
    output_path = _prior_output_path(manifest, manifest_path)
    if output_path is not None:
        return output_path.name
    cli_args = manifest.get("cli_args")
    if isinstance(cli_args, dict):
        output = cli_args.get("output")
        if isinstance(output, str) and output.strip():
            return Path(output).name
    return manifest_path.name


def _earlier_run_label(manifest: dict, manifest_path: Path) -> str:
    instant = _manifest_instant(manifest, manifest_path)
    run_date = _format_manifest_run_date(instant)
    file_name = _manifest_output_basename(manifest, manifest_path)
    return f"{run_date} — {file_name}"


def _earlier_run_label_with_seconds(instant: datetime, base_label: str) -> str:
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=timezone.utc)
    run_date = instant.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    separator = " — "
    file_name = base_label.split(separator, 1)[1] if separator in base_label else base_label
    return f"{run_date}{separator}{file_name}"


def _earlier_run_options_with_unique_labels(
    options: list[_EarlierRunOption],
) -> list[_EarlierRunOption]:
    """Return options whose labels are unique for the Compare with selectbox."""
    label_counts: dict[str, int] = {}
    for option in options:
        label_counts[option.label] = label_counts.get(option.label, 0) + 1

    with_seconds: list[_EarlierRunOption] = []
    for option in options:
        if label_counts.get(option.label, 0) > 1:
            with_seconds.append(
                _EarlierRunOption(
                    manifest_path=option.manifest_path,
                    label=_earlier_run_label_with_seconds(option.sort_instant, option.label),
                    sort_instant=option.sort_instant,
                )
            )
        else:
            with_seconds.append(option)

    label_counts = {}
    for option in with_seconds:
        label_counts[option.label] = label_counts.get(option.label, 0) + 1

    unique_labels: list[_EarlierRunOption] = []
    for option in with_seconds:
        if label_counts.get(option.label, 0) > 1:
            folder_name = option.manifest_path.parent.name
            unique_labels.append(
                _EarlierRunOption(
                    manifest_path=option.manifest_path,
                    label=f"{option.label} ({folder_name})",
                    sort_instant=option.sort_instant,
                )
            )
        else:
            unique_labels.append(option)
    return unique_labels


def _compare_with_display_labels(options: list[_EarlierRunOption]) -> dict[str, str]:
    """Map manifest path strings to unique Compare with display text."""

    display: dict[str, str] = {str(option.manifest_path): option.label for option in options}
    label_counts: dict[str, int] = {}
    for label in display.values():
        label_counts[label] = label_counts.get(label, 0) + 1
    for option in options:
        path_key = str(option.manifest_path)
        if label_counts.get(display[path_key], 1) > 1:
            display[path_key] = f"{option.label} ({option.manifest_path.parent})"
    display_counts: dict[str, int] = {}
    for label in display.values():
        display_counts[label] = display_counts.get(label, 0) + 1
    for option in options:
        path_key = str(option.manifest_path)
        if display_counts.get(display[path_key], 1) > 1:
            display[path_key] = f"{option.label} ({option.manifest_path})"
    return display


def _broad_search_roots() -> set[Path]:
    """Return broad system/user roots that must never be scanned for manifests."""
    roots: set[Path] = set()
    try:
        home = Path.home().resolve()
    except RuntimeError:
        home = None
    if home is not None:
        roots.add(home)
        roots.update(home.parents)
    for candidate in (tempfile.gettempdir(), "/tmp", "/var/tmp"):
        try:
            resolved = Path(candidate).resolve()
        except OSError:
            continue
        roots.add(resolved)
        roots.update(resolved.parents)
    return roots


def _is_broad_search_root(directory: Path, broad_roots: set[Path] | None = None) -> bool:
    resolved = directory.expanduser().resolve()
    if resolved == resolved.parent:
        return True
    roots = _broad_search_roots() if broad_roots is None else broad_roots
    return resolved in roots


def _collect_discovery_roots(current_manifest_path: Path) -> list[tuple[Path, int]]:
    """Return safe ``(directory, max_depth)`` roots near the current manifest."""
    current_resolved = current_manifest_path.expanduser().resolve()
    broad_roots = _broad_search_roots()
    search_roots: list[tuple[Path, int]] = []
    parent = current_resolved.parent
    if parent.is_dir() and not _is_broad_search_root(parent, broad_roots):
        search_roots.append((parent, 2))
    grandparent = parent.parent
    if (
        grandparent != parent
        and grandparent.is_dir()
        and not _is_broad_search_root(grandparent, broad_roots)
    ):
        search_roots.append((grandparent, 1))
    return search_roots


def _iter_bounded_manifest_paths(
    search_roots: list[tuple[Path, int]],
    *,
    max_dirs: int = _MAX_DISCOVERY_DIRS,
) -> list[Path]:
    """Discover ``manifest.json`` files with bounded depth and per-root directory cap."""
    candidates: list[Path] = []
    visited_dirs: set[Path] = set()

    for root_dir, max_depth in search_roots:
        queue: deque[tuple[Path, int]] = deque([(root_dir, max_depth)])
        scanned_dirs = 0

        while queue and scanned_dirs < max_dirs:
            directory, remaining_depth = queue.popleft()
            if directory in visited_dirs:
                continue
            visited_dirs.add(directory)
            scanned_dirs += 1

            manifest_candidate = directory / "manifest.json"
            try:
                if manifest_candidate.is_file():
                    candidates.append(manifest_candidate)
            except OSError:
                pass

            if remaining_depth <= 0:
                continue

            child_dirs: list[Path] = []
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        name = entry.name
                        if name.startswith(".") or name in _IGNORED_DISCOVERY_DIRS:
                            continue
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                child_dirs.append(Path(entry.path))
                        except OSError:
                            continue
            except OSError:
                continue

            for child_dir in sorted(child_dirs, reverse=True):
                if child_dir not in visited_dirs:
                    queue.append((child_dir, remaining_depth - 1))

    return candidates


def _discovery_cache_key(
    current_manifest_path: Path,
    current_manifest: dict,
) -> tuple[object, ...]:
    current_resolved = current_manifest_path.expanduser().resolve()
    current_instant = _manifest_instant(current_manifest, current_manifest_path).isoformat()
    prev_ref = current_manifest.get("previous_run")
    prev_path: Path | None = None
    prev_mtime: int | None = None
    if isinstance(prev_ref, str) and prev_ref.strip():
        try:
            prev_path = Path(prev_ref).expanduser().resolve()
            prev_mtime = prev_path.stat().st_mtime_ns
        except OSError:
            pass
    root_mtimes: list[tuple[str, int | None]] = []
    for root, depth in _collect_discovery_roots(current_manifest_path):
        try:
            mtime: int | None = root.stat().st_mtime_ns
        except OSError:
            mtime = None
        root_mtimes.append((str(root), mtime))
        if depth >= 2:
            runs_subdir = root / "runs"
            if runs_subdir.is_dir():
                try:
                    runs_mtime: int | None = runs_subdir.stat().st_mtime_ns
                except OSError:
                    runs_mtime = None
                root_mtimes.append((str(runs_subdir), runs_mtime))
    return (
        _COMPARE_WITH_DISCOVERY_CACHE_VERSION,
        str(current_resolved),
        current_instant,
        prev_path,
        prev_mtime,
        tuple(root_mtimes),
    )


def _discover_earlier_run_options(
    current_manifest_path: Path,
    current_manifest: dict,
) -> list[_EarlierRunOption]:
    current_resolved = current_manifest_path.expanduser().resolve()
    current_instant = _manifest_instant(current_manifest, current_manifest_path)
    search_roots = _collect_discovery_roots(current_manifest_path)
    candidates = _iter_bounded_manifest_paths(search_roots)
    prev_ref = current_manifest.get("previous_run")
    explicit_previous = (
        Path(prev_ref).expanduser().resolve()
        if isinstance(prev_ref, str) and prev_ref.strip()
        else None
    )
    if explicit_previous is not None:
        candidates.append(explicit_previous)

    options: list[_EarlierRunOption] = []
    seen: set[Path] = {current_resolved}
    for candidate_path in candidates:
        resolved = candidate_path.expanduser().resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        manifest = _load_readable_manifest(resolved)
        if manifest is None:
            continue
        instant = _manifest_instant(manifest, resolved)
        if instant >= current_instant and resolved != explicit_previous:
            continue
        options.append(
            _EarlierRunOption(
                manifest_path=resolved,
                label=_earlier_run_label(manifest, resolved),
                sort_instant=instant,
            )
        )

    options.sort(key=lambda option: option.sort_instant, reverse=True)
    return _earlier_run_options_with_unique_labels(options)


def _compare_with_session_key(xlsx: str) -> str:
    return f"{_COMPARE_WITH_SESSION_PREFIX}::{Path(xlsx).resolve()}"


def _render_compare_with_selector(
    *,
    xlsx: str,
    manifest_data: dict | None,
    current_manifest_path: Path | None,
) -> Path | None:
    """Render the Compare with list; persist the choice in session state only."""

    session_key = _compare_with_session_key(xlsx)
    if not isinstance(manifest_data, dict) or current_manifest_path is None:
        st.selectbox(
            "Compare with",
            [_COMPARE_WITH_NONE_LABEL],
            index=0,
            key=session_key,
            disabled=True,
        )
        return None

    cache_session_key = f"{_COMPARE_WITH_OPTIONS_CACHE_PREFIX}::{Path(xlsx).resolve()}"
    cache_key = _discovery_cache_key(current_manifest_path, manifest_data)
    cached = st.session_state.get(cache_session_key)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == cache_key:
        earlier_options = cached[1]
    else:
        earlier_options = _discover_earlier_run_options(current_manifest_path, manifest_data)
        st.session_state[cache_session_key] = (cache_key, earlier_options)
    display_labels = _compare_with_display_labels(earlier_options)
    option_keys = [_COMPARE_WITH_NONE_LABEL] + [
        str(option.manifest_path) for option in earlier_options
    ]

    default_index = 0
    prev_ref = manifest_data.get("previous_run")
    if isinstance(prev_ref, str) and prev_ref.strip():
        prev_resolved = Path(prev_ref).expanduser().resolve()
        for index, option in enumerate(earlier_options, start=1):
            if option.manifest_path.resolve() == prev_resolved:
                default_index = index
                break

    if session_key not in st.session_state:
        st.session_state[session_key] = option_keys[default_index]
    else:
        stored = st.session_state[session_key]
        if stored not in option_keys and isinstance(stored, str):
            label_matches = [
                option
                for option in earlier_options
                if display_labels.get(str(option.manifest_path)) == stored or option.label == stored
            ]
            if len(label_matches) == 1:
                st.session_state[session_key] = str(label_matches[0].manifest_path)
            else:
                st.session_state[session_key] = option_keys[default_index]
        elif stored not in option_keys:
            st.session_state[session_key] = option_keys[default_index]

    def _format_compare_option(option_key: str) -> str:
        if option_key == _COMPARE_WITH_NONE_LABEL:
            return option_key
        return display_labels.get(option_key, option_key)

    chosen_key = st.selectbox(
        "Compare with",
        option_keys,
        key=session_key,
        format_func=_format_compare_option,
    )
    if chosen_key == _COMPARE_WITH_NONE_LABEL:
        return None
    return Path(chosen_key).expanduser().resolve()


def _resolve_chosen_prior_run(chosen_manifest_path: Path | None) -> _ChosenPriorRun:
    if chosen_manifest_path is None:
        return _ChosenPriorRun(None, None, None)
    resolved = chosen_manifest_path.expanduser().resolve()
    manifest = _load_readable_manifest(resolved)
    if manifest is None:
        return _ChosenPriorRun(resolved, None, None)
    try:
        prior_summary, _ = load_prior_summary(manifest, manifest_path=resolved)
    except Exception:
        prior_summary = None
    return _ChosenPriorRun(resolved, manifest, prior_summary)


def _cli_index_path(manifest: dict) -> str | None:
    cli_args = manifest.get("cli_args")
    if isinstance(cli_args, dict):
        index = cli_args.get("index")
        if isinstance(index, str) and index.strip():
            return index.strip()
    data_files = manifest.get("data_files")
    if isinstance(data_files, dict) and data_files:
        first_key = next(iter(data_files))
        if isinstance(first_key, str):
            return first_key
    return None


def _config_simulation_count(manifest: dict) -> object | None:
    config = manifest.get("config")
    if not isinstance(config, dict):
        return None
    for key in ("N_SIMULATIONS", "n_simulations", "Number of simulations"):
        if key in config:
            return config.get(key)
    return None


def _runtime_difference_notices(
    current_manifest: dict,
    prior_manifest: dict,
) -> list[str]:
    notices: list[str] = []
    prior_seed = prior_manifest.get("seed")
    current_seed = current_manifest.get("seed")
    if prior_seed != current_seed:
        notices.append(
            f"Seed differs between runs ({prior_seed} vs {current_seed}); "
            "changes in results may come from this."
        )

    prior_index = _cli_index_path(prior_manifest)
    current_index = _cli_index_path(current_manifest)
    if prior_index != current_index:
        notices.append(
            f"Index file differs between runs ({prior_index} vs {current_index}); "
            "changes in results may come from this."
        )

    prior_sims = _config_simulation_count(prior_manifest)
    current_sims = _config_simulation_count(current_manifest)
    if prior_sims != current_sims:
        notices.append(
            f"Number of simulations differs between runs ({prior_sims} vs {current_sims}); "
            "changes in results may come from this."
        )
    return notices


def _render_run_comparison_tables(
    *,
    summary: pd.DataFrame,
    manifest_data: dict | None,
    chosen_prior: _ChosenPriorRun,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    if (
        not isinstance(manifest_data, dict)
        or chosen_prior.manifest is None
        or chosen_prior.summary is None
    ):
        return None, None

    for notice in _runtime_difference_notices(manifest_data, chosen_prior.manifest):
        st.markdown(notice)

    cfg_diff_df, metric_diff_df = build_run_diff(
        manifest_data,
        chosen_prior.manifest,
        summary,
        chosen_prior.summary,
    )
    st.subheader("Configuration changes")
    st.dataframe(cfg_diff_df, use_container_width=True)
    st.subheader("Metric changes")
    st.dataframe(metric_diff_df, use_container_width=True)
    return cfg_diff_df, metric_diff_df


def _check_previous_run_availability(
    manifest_data: dict | None,
) -> _PreviousRunAvailability:
    """Check whether ``manifest_data['previous_run']`` points to a readable manifest."""

    if not isinstance(manifest_data, dict):
        return _PreviousRunAvailability(
            available=False,
            prior_manifest_path=None,
            message=(
                "Comparison unavailable: missing artifact `manifest_data['previous_run']`. "
                "Expected file path to prior `manifest.json` in the current manifest."
            ),
        )

    prev_ref = manifest_data.get("previous_run")
    expected_path = (
        str(Path(prev_ref).expanduser())
        if isinstance(prev_ref, str) and prev_ref.strip()
        else "<unset>"
    )

    try:
        prior_manifest, prior_manifest_path = load_prior_manifest(manifest_data)
    except Exception as exc:
        return _PreviousRunAvailability(
            available=False,
            prior_manifest_path=Path(expected_path) if expected_path != "<unset>" else None,
            message=(
                "Comparison unavailable: unreadable artifact `manifest_data['previous_run']` "
                f"at expected file path `{expected_path}` ({exc})."
            ),
        )

    if prior_manifest is not None and prior_manifest_path is not None:
        expected_summary = _prior_output_path(prior_manifest, prior_manifest_path)
        try:
            prior_summary, prior_summary_path = load_prior_summary(
                prior_manifest, manifest_path=prior_manifest_path
            )
        except Exception as exc:
            expected_summary_text = str(expected_summary) if expected_summary else "<unset>"
            return _PreviousRunAvailability(
                available=False,
                prior_manifest_path=prior_manifest_path,
                message=(
                    "Comparison unavailable: unreadable prior output workbook referenced by "
                    f"`manifest_data['previous_run']`; expected output file "
                    f"`{expected_summary_text}` ({exc})."
                ),
            )
        if prior_summary is None:
            resolved_summary_path = prior_summary_path or expected_summary
            expected_summary_text = (
                str(resolved_summary_path) if resolved_summary_path else "<unset>"
            )
            missing_target = (
                "prior output workbook"
                if resolved_summary_path is not None
                else "`cli_args.output` path in the prior manifest"
            )
            return _PreviousRunAvailability(
                available=False,
                prior_manifest_path=prior_manifest_path,
                message=(
                    f"Comparison unavailable: missing {missing_target} referenced by "
                    f"`manifest_data['previous_run']`; expected output file "
                    f"`{expected_summary_text}`."
                ),
            )
        return _PreviousRunAvailability(
            available=True,
            prior_manifest_path=prior_manifest_path,
            message=None,
            prior_manifest=prior_manifest,
            prior_summary=prior_summary,
        )

    if prior_manifest_path is None:
        return _PreviousRunAvailability(
            available=False,
            prior_manifest_path=None,
            message=(
                "Comparison unavailable: missing artifact `manifest_data['previous_run']`. "
                "Expected file path to prior `manifest.json` in the current manifest."
            ),
        )

    return _PreviousRunAvailability(
        available=False,
        prior_manifest_path=prior_manifest_path,
        message=(
            "Comparison unavailable: missing artifact `manifest_data['previous_run']` "
            f"at expected file path `{prior_manifest_path}`."
        ),
    )


def _render_explain_results(
    *,
    summary: pd.DataFrame,
    manifest_data: dict | None,
    xlsx: str,
    combination: str | None = None,
) -> None:
    try:
        panel_kwargs: dict[str, object] = {
            "summary_df": summary,
            "manifest": manifest_data,
            "xlsx_path": xlsx,
        }
        params = inspect.signature(render_explain_results_panel).parameters
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if accepts_var_kw or "combination" in params:
            panel_kwargs["combination"] = combination
        render_explain_results_panel(**panel_kwargs)
    except ModuleNotFoundError:
        st.info("LLM features unavailable. Install .[llm] to enable Explain Results.")
    except Exception as exc:
        exc_type = type(exc).__name__
        logger.warning("Explain Results panel failed (%s).", exc_type)
        st.warning(f"Explain Results panel unavailable ({exc_type}).")


def _render_comparison_panel(
    *,
    summary: pd.DataFrame,
    manifest_data: dict | None,
    xlsx: str,
    combination: str | None = None,
    chosen_prior: _ChosenPriorRun | None = None,
    render_panel: Callable[..., None] = render_comparison_llm_panel,
) -> _PreviousRunAvailability:
    """Render comparison panel or a specific availability message."""

    st.subheader("LLM Comparison")
    if (
        chosen_prior is not None
        and chosen_prior.manifest is not None
        and chosen_prior.summary is not None
        and chosen_prior.manifest_path is not None
    ):
        availability = _PreviousRunAvailability(
            available=True,
            prior_manifest_path=chosen_prior.manifest_path,
            message=None,
            prior_manifest=chosen_prior.manifest,
            prior_summary=chosen_prior.summary,
        )
    elif chosen_prior is not None and chosen_prior.manifest_path is not None:
        availability = _PreviousRunAvailability(
            available=False,
            prior_manifest_path=chosen_prior.manifest_path,
            message=(
                "Comparison unavailable: unreadable prior manifest or missing prior output workbook "
                f"for `{chosen_prior.manifest_path}`."
            ),
        )
    else:
        availability = _PreviousRunAvailability(
            available=False,
            prior_manifest_path=None,
            message=(
                "Comparison unavailable: choose an earlier run in Compare with, or leave "
                f"`{_COMPARE_WITH_NONE_LABEL}` to skip comparison."
            ),
        )
    if availability.available and availability.prior_manifest_path is not None:
        run_key = f"{Path(xlsx).resolve()}::{availability.prior_manifest_path.resolve()}"
        requested_combination, effective_prior_combination = (
            resolve_comparison_combination_requests(
                summary,
                combination=combination,
                prior_summary=availability.prior_summary,
                current_manifest=manifest_data,
                prior_manifest=availability.prior_manifest,
            )
            if availability.prior_summary is not None
            else (combination, combination)
        )
        current_fingerprint = _payload_fingerprint(
            summary, manifest_data, combination=requested_combination
        )
        prior_fingerprint = (
            _payload_fingerprint(
                availability.prior_summary,
                availability.prior_manifest,
                combination=effective_prior_combination,
            )
            if availability.prior_summary is not None
            else ""
        )
        panel_kwargs: dict[str, object] = {
            "summary_df": summary,
            "manifest_data": manifest_data,
            "run_key": run_key,
        }
        params = inspect.signature(render_panel).parameters
        accepts_var_kw = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
        )
        if accepts_var_kw or "prior_summary_df" in params:
            panel_kwargs["prior_summary_df"] = availability.prior_summary
        if accepts_var_kw or "prior_manifest_data" in params:
            panel_kwargs["prior_manifest_data"] = availability.prior_manifest
        if accepts_var_kw or "prior_manifest_path" in params:
            panel_kwargs["prior_manifest_path"] = availability.prior_manifest_path
        if accepts_var_kw or "input_fingerprint" in params:
            panel_kwargs["input_fingerprint"] = f"{current_fingerprint}::{prior_fingerprint}"
        if accepts_var_kw or "combination" in params:
            panel_kwargs["combination"] = combination
        render_panel(**panel_kwargs)
    elif availability.message:
        st.info(availability.message)
    return availability


def _default_results_path() -> str:
    """Return the in-session wizard output path or the legacy default workbook."""
    return current_results_path(st.session_state) or _DEF_XLSX


def _resolve_selected_combination(summary: pd.DataFrame, xlsx: str) -> str | None:
    """Render and return the selected sweep combination for a multi-Total Summary."""

    available = list_summary_combinations(summary)
    if not available:
        return None
    if len(available) == 1:
        selected = available[0]
        if hasattr(st, "caption"):
            st.caption(f"Combination: {selected}")
        return selected
    selector_key = f"results_selected_combination::{Path(xlsx).resolve()}"
    if selector_key in st.session_state and st.session_state[selector_key] not in available:
        st.session_state.pop(selector_key, None)
    selected = st.selectbox(
        "Combination",
        list(available),
        index=0,
        key=selector_key,
    )
    if hasattr(st, "caption"):
        st.caption(f"Selected combination: {selected}")
    return str(selected)


def _overlay_total_return(
    summary: pd.DataFrame, *, combination: str | int | None = None
) -> float | None:
    return select_portfolio_total(
        summary, (SUMMARY_ANN_RETURN_COLUMN,), combination=combination
    ).metrics.get(SUMMARY_ANN_RETURN_COLUMN)


def _format_total_metric(total_metrics: dict[str, float], column: str) -> str:
    """Format a portfolio Total-row metric, or N/A when no Total value exists."""

    value = total_metrics.get(column)
    return "N/A" if value is None else f"{value:.2%}"


def main() -> None:
    st.title("Results")
    xlsx, theme_path = render_settings_sidebar(_default_results_path())
    apply_theme(theme_path)
    if not Path(xlsx).exists():
        st.info(RESULTS_EMPTY_STATE_MESSAGE)
        st.stop()
    summary, paths = load_results_workbook(xlsx)

    # Load manifest if available for display and export embedding
    manifest_data = None
    manifest_path = manifest_path_for_output(xlsx)
    if manifest_path.exists():
        try:
            manifest_data = json.loads(manifest_path.read_text())
            seed = manifest_data.get("seed")
            if seed is not None:
                st.caption(f"Seed: {seed}")
        except Exception:
            manifest_data = None

    months = st.sidebar.slider("Months", 1, summary.shape[0], summary.shape[0])

    selected_combination = _resolve_selected_combination(summary, xlsx)

    st.subheader("Key Metrics")
    col1, col2, col3, col4 = st.columns(4)
    te_column = None
    if SUMMARY_TE_COLUMN in summary:
        te_column = SUMMARY_TE_COLUMN
    elif SUMMARY_TRACKING_ERROR_LEGACY_COLUMN in summary:
        te_column = SUMMARY_TRACKING_ERROR_LEGACY_COLUMN
    metric_columns = tuple(
        col
        for col in (
            te_column,
            SUMMARY_CVAR_COLUMN,
            SUMMARY_BREACH_PROB_COLUMN,
            SUMMARY_ANN_RETURN_COLUMN,
        )
        if col is not None
    )
    total_selection = select_portfolio_total(
        summary,
        metric_columns,
        combination=selected_combination,
    )
    total_metrics = total_selection.metrics
    if te_column is not None:
        col1.metric(
            "Tracking Error",
            _format_total_metric(total_metrics, te_column),
            help=tooltip("monthly_TE"),
        )
    if SUMMARY_CVAR_COLUMN in summary:
        col2.metric(
            "monthly_CVaR",
            _format_total_metric(total_metrics, SUMMARY_CVAR_COLUMN),
            help=tooltip("monthly_CVaR"),
        )
    if SUMMARY_BREACH_PROB_COLUMN in summary:
        col3.metric(
            "Breach Prob",
            _format_total_metric(total_metrics, SUMMARY_BREACH_PROB_COLUMN),
            help=tooltip("breach probability"),
        )
    total_return = total_metrics.get(SUMMARY_ANN_RETURN_COLUMN)
    if total_return is not None:
        col4.metric(
            "Overlay Total",
            f"{total_return:.2%}",
            help=tooltip("overlay total"),
        )
    elif SUMMARY_ANN_RETURN_COLUMN in summary and total_selection.status in {
        "ambiguous",
        "missing_combination",
    }:
        col4.metric(
            "Overlay Total",
            "N/A",
            help=tooltip("overlay total"),
        )
    if total_selection.status in {"ambiguous", "missing_combination"} and total_selection.reason:
        if hasattr(st, "warning"):
            st.warning(total_selection.reason)
        elif hasattr(st, "info"):
            st.info(total_selection.reason)

    current_manifest_path = manifest_path if manifest_path.exists() else None
    chosen_manifest_path = _render_compare_with_selector(
        xlsx=xlsx,
        manifest_data=manifest_data,
        current_manifest_path=current_manifest_path,
    )
    chosen_prior = _resolve_chosen_prior_run(chosen_manifest_path)
    if chosen_manifest_path is not None:
        _render_run_comparison_tables(
            summary=summary,
            manifest_data=manifest_data,
            chosen_prior=chosen_prior,
        )

    _render_explain_results(
        summary=summary,
        manifest_data=manifest_data,
        xlsx=xlsx,
        combination=selected_combination,
    )
    _render_comparison_panel(
        summary=summary,
        manifest_data=manifest_data,
        xlsx=xlsx,
        combination=selected_combination,
        chosen_prior=chosen_prior,
    )

    if "Config" in summary.columns:
        config_options = summary["Config"].unique().tolist()
        agents = st.sidebar.multiselect("Agents", config_options, config_options)
    else:
        if summary.index.name:
            agent_options = summary.index.tolist()
        else:
            agent_options = summary.index.tolist() if len(summary.index) > 0 else ["All"]
        agents = st.sidebar.multiselect("Agents", agent_options, agent_options)
    st.sidebar.number_input("Risk-free rate", value=0.0)
    auto = st.sidebar.checkbox("Auto-refresh")
    interval = st.sidebar.number_input("Refresh every (s)", 5, 300, 60)

    tab_names = list(PLOTS) + ["Diagnostics"]
    tabs = st.tabs(tab_names)

    for name, tab in zip(tab_names[:-1], tabs[:-1]):
        fn = _get_plot_fn(PLOTS[name])
        with tab:
            if name == "Headline":
                st.plotly_chart(fn(summary), use_container_width=True)
            elif paths is not None:
                sub_paths = paths[agents].iloc[:, :months]
                st.plotly_chart(fn(sub_paths), use_container_width=True)

    with tabs[-1]:
        st.dataframe(summary)

    # Export buttons
    col1, col2, col3 = st.columns(3)

    with col1:
        # PNG export with error handling
        try:
            render_png_download(
                st,
                key="results_headline_png",
                label="Download PNG",
                fig=_get_plot_fn(PLOTS["Headline"])(summary),
                file_name="risk_return.png",
            )
        except RuntimeError as e:
            if "kaleido" in str(e).lower() or "chrome" in str(e).lower():
                st.warning(
                    "📷 PNG export requires Kaleido or Chrome/Chromium. Install via `pip install kaleido` or `sudo apt-get install -y chromium-browser`"
                )
                st.info(
                    "💡 Tip: Use browser screenshot or install Kaleido (preferred) or Chrome for PNG exports"
                )
            else:
                st.error(f"PNG export error: {e}")

    with col2:
        # Excel download
        with open(xlsx, "rb") as fh:
            st.download_button("Download XLSX", fh, file_name=Path(xlsx).name)

    with col3:
        # Export packet button
        def _render_packet_downloads(paths: tuple[str, str]) -> None:
            pptx_path, excel_path = paths
            st.success("✅ Export packet created!")
            with open(pptx_path, "rb") as pptx_file:
                st.download_button(
                    "📋 Download PowerPoint",
                    pptx_file.read(),
                    file_name=Path(pptx_path).name,
                    mime="application/vnd.openxmlformats-officedocument.presentationml.presentation",
                )
            with open(excel_path, "rb") as excel_file:
                st.download_button(
                    "📊 Download Enhanced Excel",
                    excel_file.read(),
                    file_name=Path(excel_path).name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

        def _packet_args() -> dict[str, object]:
            sys.path.append(str(Path(__file__).parents[1]))
            fig = _get_plot_fn(PLOTS["Headline"])(summary)
            raw_returns_dict = {SUMMARY_SHEET_NAME: summary}
            inputs_dict = {
                "Data_Source": xlsx,
                "Generated_At": str(pd.Timestamp.now()),
                "Summary_Rows": len(summary),
            }
            base_name = f"committee_packet_{int(time.time())}"

            prev_manifest_data = chosen_prior.manifest
            prev_summary_df = chosen_prior.summary

            stress_delta_df = None
            try:
                stress_delta_df = pd.read_excel(xlsx, sheet_name="StressDelta")
                if stress_delta_df.empty:
                    stress_delta_df = None
            except (FileNotFoundError, PermissionError, ValueError, OSError):
                stress_delta_df = None

            return {
                "figs": [fig],
                "summary_df": summary,
                "raw_returns_dict": raw_returns_dict,
                "inputs_dict": inputs_dict,
                "base_filename": base_name,
                "manifest": manifest_data,
                "prev_summary_df": prev_summary_df,
                "prev_manifest": prev_manifest_data,
                "stress_delta_df": stress_delta_df,
            }

        try:
            from pa_core.reporting.export_packet import create_export_packet_async

            async def _create_packet_async() -> tuple[str, str]:
                return await create_export_packet_async(**_packet_args())

            render_async_export_button(
                st,
                key="results_committee_packet",
                label="📦 Export Committee Packet",
                factory=_create_packet_async,
                on_ready=_render_packet_downloads,
                pending_message="Creating export packet...",
            )
        except RuntimeError as e:
            if (
                "kaleido" in str(e).lower()
                or "chrome" in str(e).lower()
                or "chromium" in str(e).lower()
            ):
                st.error(
                    "📷 Export packet requires Kaleido or Chrome/Chromium for chart generation."
                )
                st.info(
                    "Install with: `pip install kaleido` or `sudo apt-get install chromium-browser`"
                )
            else:
                st.error(f"Export packet failed: {e}")
        except Exception as e:
            st.error(f"Unexpected error creating export packet: {e}")
            st.info("Please check your environment and try individual exports instead.")

    if auto:
        time.sleep(interval)
        st.rerun()


if __name__ == "__main__":
    main()
