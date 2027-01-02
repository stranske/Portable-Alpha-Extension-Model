"""Explain Results panel for the Streamlit Results page."""

from __future__ import annotations

import hashlib
import inspect
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import streamlit as st

from dashboard.components.llm_settings import (
    default_api_key,
    render_llm_destination_notice,
    render_llm_settings_expander,
    resolve_api_key_input,
    resolve_llm_provider_config,
)
from pa_core.contracts import (
    SUMMARY_COMBINATION_COLUMN,
    SUMMARY_COMBINATION_ID_COLUMN,
    filter_summary_combination,
    select_portfolio_total,
)
from pa_core.llm.result_explain import _manifest_highlights, explain_results_details

DEFAULT_QUESTIONS = (
    "Summarize the key drivers of risk and return. Highlight tracking error, CVaR, "
    "and breach probability trade-offs, then suggest one practical next step."
)

_CACHE_KEY = "explain_results_cache"
_PROVIDER_KEY = "explain_results_provider"
_API_KEY_KEY = "explain_results_api_key"
_MODEL_KEY = "explain_results_model"
_QUESTIONS_KEY = "explain_results_questions"


def _cache_bucket() -> dict[str, dict[str, Any]]:
    cache = st.session_state.get(_CACHE_KEY)
    if not isinstance(cache, dict):
        cache = {}
        st.session_state[_CACHE_KEY] = cache
    return cache


def _is_error_payload(payload: object) -> bool:
    """Recognize structured failures, including legacy empty-message error payloads."""
    return isinstance(payload, Mapping) and (payload.get("status") == "error" or "error" in payload)


def _manifest_seed(manifest: Mapping[str, Any] | None) -> Any:
    if isinstance(manifest, Mapping):
        return manifest.get("seed")
    return None


def _combination_slug(combination: str | int | None) -> str:
    if combination is None:
        return ""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(combination).strip()).strip("._-")


def _normalize_combination_value(combination: str | int | None) -> str | None:
    if combination is None:
        return None
    text = str(combination).strip()
    return text or None


def _payload_fingerprint(
    summary_df: pd.DataFrame,
    manifest: Mapping[str, Any] | None,
    *,
    combination: str | int | None = None,
) -> str:
    """Bind narratives to summary values and the manifest's reproducible inputs."""
    identity = (
        {key: manifest.get(key) for key in ("seed", "run_name", "config_hash", "data_files")}
        if isinstance(manifest, Mapping)
        else {}
    )
    has_combination_col = isinstance(summary_df, pd.DataFrame) and (
        SUMMARY_COMBINATION_COLUMN in summary_df.columns
        or SUMMARY_COMBINATION_ID_COLUMN in summary_df.columns
    )
    normalized_combo = _normalize_combination_value(combination)
    scoped_summary = summary_df
    combination_meta: dict[str, Any] = {}
    if normalized_combo is not None or has_combination_col:
        selection = select_portfolio_total(summary_df, (), combination=combination)
        if selection.is_resolved and selection.combination is not None:
            scoped_summary = filter_summary_combination(summary_df, selection.combination)
            combination_meta["combination"] = selection.combination
        elif normalized_combo is not None or selection.status in {
            "ambiguous",
            "missing_combination",
        }:
            combination_meta["combination"] = normalized_combo
            combination_meta["combination_status"] = selection.status
            combination_meta["available_combinations"] = list(selection.available_combinations)
    payload: dict[str, Any] = {
        "summary": scoped_summary.to_dict(orient="split"),
        "manifest_identity": identity,
        # Reuse the prompt projection so its CLI provenance cannot drift from
        # the cache binding when a new prompt-relevant field is added.
        "prompt_manifest": _manifest_highlights(manifest),
        **combination_meta,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    ).hexdigest()


def _cache_key(
    *,
    xlsx_path: str,
    manifest: Mapping[str, Any] | None,
    provider: str,
    model: str,
    questions: str,
    payload_fingerprint: str,
    combination: str | int | None = None,
) -> str:
    payload: dict[str, Any] = {
        "xlsx_path": xlsx_path,
        "manifest_seed": _manifest_seed(manifest),
        "provider": provider,
        "model": model,
        "questions": questions,
        "payload_fingerprint": payload_fingerprint,
    }
    normalized_combo = _normalize_combination_value(combination)
    if normalized_combo is not None:
        payload["combination"] = normalized_combo
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    ).hexdigest()
    return digest[:16]


def _inputs_summary(
    *,
    xlsx_path: str,
    manifest: Mapping[str, Any] | None,
    provider: str,
    model: str,
    questions: str,
    payload_fingerprint: str,
    combination: str | int | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "xlsx_path": str(Path(xlsx_path)),
        "manifest_seed": _manifest_seed(manifest),
        "provider": provider,
        "model": model,
        "questions": questions,
        "payload_fingerprint": payload_fingerprint,
    }
    normalized_combo = _normalize_combination_value(combination)
    if normalized_combo is not None:
        summary["combination"] = normalized_combo
    return summary


def render_explain_results_panel(
    *,
    summary_df: pd.DataFrame,
    manifest: Mapping[str, Any] | None,
    xlsx_path: str,
    combination: str | int | None = None,
) -> None:
    """Render Explain Results controls and output."""

    st.subheader("Explain Results")
    st.text_area(
        "Questions",
        value=st.session_state.get(_QUESTIONS_KEY, DEFAULT_QUESTIONS),
        key=_QUESTIONS_KEY,
        help="Use this to steer what the explanation should focus on.",
    )

    settings = render_llm_settings_expander(
        key_prefix="explain_results",
        st_module=st,
    )

    questions = st.session_state.get(_QUESTIONS_KEY) or DEFAULT_QUESTIONS
    provider = settings["provider"]
    model = settings["model"]
    api_key_key = f"{_API_KEY_KEY}::{provider}"

    cache = _cache_bucket()
    payload_fingerprint = _payload_fingerprint(summary_df, manifest, combination=combination)
    cache_key = _cache_key(
        xlsx_path=xlsx_path,
        manifest=manifest,
        provider=provider,
        model=model,
        questions=questions,
        payload_fingerprint=payload_fingerprint,
        combination=combination,
    )
    cached = cache.get(cache_key)
    if isinstance(cached, Mapping) and _is_error_payload(cached.get("payload")):
        # Older releases cached helper failures as normal output. Drop those entries so an upgraded
        # panel retries instead of showing a stale error with completed-result downloads.
        cache.pop(cache_key, None)
        cached = None

    render_llm_destination_notice(provider=provider, model=model, st_module=st)
    if st.button("Explain Results", key=f"explain_results_btn_{cache_key}"):
        with st.spinner("Generating explanation..."):
            if cached is None:
                try:
                    raw_key = st.session_state.get(api_key_key)
                    resolved_key = resolve_api_key_input(raw_key) or default_api_key(provider)
                    config = resolve_llm_provider_config(
                        provider=provider,
                        model=model or None,
                        api_key=resolved_key,
                    )

                    explain_kwargs: dict[str, Any] = {
                        "questions": questions,
                        "llm_config": config,
                    }
                    if combination is not None:
                        explain_kwargs["combination"] = combination
                    else:
                        explain_params = inspect.signature(explain_results_details).parameters
                        if "combination" in explain_params or any(
                            param.kind == inspect.Parameter.VAR_KEYWORD
                            for param in explain_params.values()
                        ):
                            explain_kwargs["combination"] = None

                    text, trace_url, payload = explain_results_details(
                        summary_df,
                        manifest,
                        **explain_kwargs,
                    )
                    if _is_error_payload(payload):
                        if payload.get("error_category") == "missing_extra":
                            st.error(
                                "LLM features unavailable. Install .[llm] to enable Explain Results."
                            )
                        else:
                            st.error("Failed to generate explanation.")
                        return
                    resolved_combo = (
                        payload.get("combination") if isinstance(payload, Mapping) else None
                    ) or _normalize_combination_value(combination)
                    cached = {
                        "text": text,
                        "payload_fingerprint": payload_fingerprint,
                        "trace_url": trace_url,
                        "payload": payload,
                        "combination": resolved_combo,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                        "inputs_summary": _inputs_summary(
                            xlsx_path=xlsx_path,
                            manifest=manifest,
                            provider=config.provider_name,
                            model=config.model_name or "",
                            questions=questions,
                            payload_fingerprint=payload_fingerprint,
                            combination=resolved_combo,
                        ),
                    }
                    cache[cache_key] = cached
                except ModuleNotFoundError:
                    st.error("LLM features unavailable. Install .[llm] to enable Explain Results.")
                    return
                except ValueError as exc:
                    st.error(str(exc))
                    return
                except Exception:
                    st.error("Failed to generate explanation.")
                    return

    if cached is None:
        st.info("Click Explain Results to generate a summary.")
        return

    st.markdown(cached["text"])
    if cached.get("trace_url"):
        st.caption(f"Trace URL: {cached['trace_url']}")

    cached_combo = cached.get("combination") or _normalize_combination_value(combination)
    combo_slug = _combination_slug(cached_combo)
    combo_suffix = f"_{combo_slug}" if combo_slug else ""
    txt_name = f"explain_results_{Path(xlsx_path).stem}{combo_suffix}.txt"
    json_name = f"explain_results_{Path(xlsx_path).stem}{combo_suffix}.json"

    json_payload: dict[str, Any] = {
        "text": cached["text"],
        "payload_fingerprint": cached["payload_fingerprint"],
        "trace_url": cached.get("trace_url"),
        "created_at": cached["created_at"],
        "inputs_summary": cached["inputs_summary"],
        "payload": cached.get("payload", {}),
    }
    if cached_combo is not None:
        json_payload["combination"] = cached_combo

    txt_header_lines = []
    if cached_combo is not None:
        txt_header_lines.append(f"Combination: {cached_combo}")
    txt_header_lines.append(f"Input fingerprint: {cached['payload_fingerprint']}")
    txt_data = "\n".join(txt_header_lines) + f"\n\n{cached['text']}"

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download TXT",
            data=txt_data,
            file_name=txt_name,
            mime="text/plain",
        )
    with col2:
        st.download_button(
            "Download JSON",
            data=json.dumps(json_payload, sort_keys=True, indent=2, default=str),
            file_name=json_name,
            mime="application/json",
        )


__all__ = ["render_explain_results_panel"]
