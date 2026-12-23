"""Results page showing simulation outputs and plots."""

from __future__ import annotations

import inspect
import json
import sys
import time
from dataclasses import dataclass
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
)
from pa_core.llm.compare_runs import load_prior_manifest, load_prior_summary


@dataclass(frozen=True)
class _PreviousRunAvailability:
    available: bool
    prior_manifest_path: Path | None
    message: str | None
    prior_manifest: dict | None = None
    prior_summary: pd.DataFrame | None = None


def _prior_output_path(prior_manifest: dict | None, prior_manifest_path: Path) -> Path | None:
    if not isinstance(prior_manifest, dict):
        return None
    artifact_paths = prior_manifest.get("artifact_paths")
    output = artifact_paths.get("output") if isinstance(artifact_paths, dict) else None
    if not isinstance(output, str) or not output.strip():
        cli_args = prior_manifest.get("cli_args")
        if not isinstance(cli_args, dict):
            return None
        output = cli_args.get("output")
        if not isinstance(output, str) or not output.strip():
            return None
    output_path = Path(output).expanduser()
    if not output_path.is_absolute():
        output_path = prior_manifest_path.expanduser().parent / output_path
    return output_path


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
    except Exception:
        st.info("LLM features unavailable. Install .[llm] to enable Explain Results.")


def _render_comparison_panel(
    *,
    summary: pd.DataFrame,
    manifest_data: dict | None,
    xlsx: str,
    combination: str | None = None,
    render_panel: Callable[..., None] = render_comparison_llm_panel,
) -> _PreviousRunAvailability:
    """Render comparison panel or a specific availability message."""

    st.subheader("LLM Comparison")
    availability = _check_previous_run_availability(manifest_data)
    if availability.available and availability.prior_manifest_path is not None:
        run_key = f"{Path(xlsx).resolve()}::{availability.prior_manifest_path.resolve()}"
        current_fingerprint = _payload_fingerprint(
            summary, manifest_data, combination=combination
        )
        prior_fingerprint = (
            _payload_fingerprint(
                availability.prior_summary,
                availability.prior_manifest,
                combination=combination,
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

            prev_manifest_data = None
            prev_summary_df = None
            prev_manifest_path = None
            if manifest_data:
                prev_ref = manifest_data.get("previous_run")
                if isinstance(prev_ref, str):
                    candidate = Path(prev_ref)
                    if candidate.exists():
                        prev_manifest_path = candidate
            if prev_manifest_path is not None:
                try:
                    prev_manifest_data = json.loads(prev_manifest_path.read_text())
                    prev_out = _prior_output_path(prev_manifest_data, prev_manifest_path)
                    if prev_out and prev_out.exists():
                        prev_summary_df = pd.read_excel(prev_out, sheet_name=SUMMARY_SHEET_NAME)
                except Exception:
                    prev_manifest_data = None
                    prev_summary_df = None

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
