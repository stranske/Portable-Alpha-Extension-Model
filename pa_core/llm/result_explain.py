"""Result explanation entrypoint for dashboard Results details."""

from __future__ import annotations

import logging
import os
import re
import time
from contextlib import nullcontext
from typing import Any, Mapping, Sequence, cast
from uuid import uuid4

import pandas as pd

from pa_core.contracts import (
    PortfolioTotalSelection,
    filter_summary_combination,
    select_portfolio_total,
    select_portfolio_total_metrics,
)
from pa_core.llm.langsmith_fleet import (
    FleetContext,
    config_fingerprint,
    hash_reference,
    record_fleet_event,
)
from pa_core.llm.prompts import build_result_explanation_prompt
from pa_core.llm.provider import LLMProviderConfig, create_llm, effective_model_name
from pa_core.llm.tracing import langsmith_tracing_context, resolve_trace_reference

logger = logging.getLogger(__name__)

_REDACTION_TOKEN = "[REDACTED]"
_MAX_ERROR_MESSAGE_LEN = 500
EXPLAIN_RESULTS_DISCLAIMER = (
    "Disclaimer: AI-generated explanation. Verify against the underlying simulation "
    "data and manifest before relying on it for investment, risk, or compliance decisions."
)


def _with_disclaimer(text: str) -> str:
    body = (text or "").rstrip()
    if not body:
        return EXPLAIN_RESULTS_DISCLAIMER
    if body.endswith(EXPLAIN_RESULTS_DISCLAIMER):
        return body
    return f"{body}\n\n{EXPLAIN_RESULTS_DISCLAIMER}"


_TAIL_ROW_LIMIT = 3
_QUANTILE_LEVELS = [0.05, 0.5, 0.95]
_METRIC_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "tracking_error": (
        "monthly_te",
        "te",
        "tracking error",
        "trackingerror",
        "trackingerr",
        "tracking_error",
        "monthly_tracking_error",
    ),
    "cvar": ("monthly_cvar", "cvar", "terminal_cvar", "cvar95"),
    "breach_probability": (
        "monthly_breachprob",
        "breachprob",
        "breach_probability",
        "breachprobability",
        "breach_prob",
    ),
}
_STRESS_DELTA_MARKERS = (
    "stressdelta",
    "stress_delta",
    "te_delta",
    "cvar_delta",
    "breach_delta",
    "delta_te",
    "delta_cvar",
    "delta_breach",
)


def _to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return str(value)


def _normalize_column_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _find_metric_column(details_df: pd.DataFrame, aliases: Sequence[str]) -> str | None:
    by_normalized: dict[str, str] = {
        _normalize_column_name(str(col)): str(col) for col in details_df.columns
    }
    for alias in aliases:
        resolved = by_normalized.get(_normalize_column_name(alias))
        if resolved:
            return resolved
    return None


def _coerce_metric_value(
    details_df: pd.DataFrame, column: str, *, combination: str | int | None = None
) -> float | None:
    # Portfolio metrics come only from the resolved Total row; sleeve rows and
    # sweep combinations are never averaged.
    return select_portfolio_total_metrics(details_df, (column,), combination=combination).get(
        column
    )


def _build_metric_catalog(
    details_df: pd.DataFrame, *, combination: str | int | None = None
) -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    labels = {
        "tracking_error": "Tracking Error",
        "cvar": "CVaR",
        "breach_probability": "Breach Probability",
    }
    metric_codes = {
        "tracking_error": "TE",
        "cvar": "CVaR",
        "breach_probability": "Breach Probability",
    }
    resolved_columns: dict[str, str] = {}
    for metric_key, aliases in _METRIC_ALIAS_GROUPS.items():
        col_name = _find_metric_column(details_df, aliases)
        if col_name:
            resolved_columns[metric_key] = col_name
    if not resolved_columns:
        return catalog
    selection = select_portfolio_total(
        details_df, tuple(resolved_columns.values()), combination=combination
    )
    if not selection.is_resolved:
        return catalog
    for metric_key, col_name in resolved_columns.items():
        metric_value = selection.metrics.get(col_name)
        if metric_value is None:
            continue
        entry: dict[str, Any] = {
            "metric": metric_codes[metric_key],
            "label": labels[metric_key],
            "value": metric_value,
            "column": col_name,
        }
        if selection.combination is not None:
            entry["combination"] = selection.combination
        catalog[metric_key] = entry
    return catalog


def _withheld_explanation_details(
    selection: PortfolioTotalSelection,
    requested_combination: str | int | None,
) -> tuple[str, str, str]:
    error_category = (
        "ambiguous_combination" if selection.status == "ambiguous" else "missing_combination"
    )
    reason = selection.reason or (
        f"Combination '{requested_combination}' could not be resolved unambiguously."
        if requested_combination is not None
        else "Multiple portfolio Total rows found without a selected combination."
    )
    if selection.available_combinations:
        choices = ", ".join(selection.available_combinations)
        guidance = (
            f"Choose one of the available combinations ({choices}) in Results or pass "
            "`combination=<label>` before generating an explanation."
        )
    else:
        guidance = (
            "Provide a Summary containing a single Total row or combination identifiers "
            "and pass `combination=<label>`."
        )
    text = f"Explanation withheld: {reason} {guidance}"
    return error_category, reason, text


def _build_basic_statistics(details_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    numeric_df = details_df.select_dtypes(include="number")
    if numeric_df.empty:
        return {}
    stat_rows = numeric_df.agg(["count", "mean", "std", "min", "max"]).to_dict()
    return cast(dict[str, dict[str, float]], _to_json_safe(stat_rows))


def _build_quantiles(details_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    numeric_df = details_df.select_dtypes(include="number")
    if numeric_df.empty:
        return {}
    quantiles = numeric_df.quantile(_QUANTILE_LEVELS).to_dict()
    return cast(dict[str, dict[str, float]], _to_json_safe(quantiles))


def _build_tail_samples(details_df: pd.DataFrame) -> list[dict[str, Any]]:
    if details_df.empty:
        return []
    tail_df = details_df.tail(_TAIL_ROW_LIMIT).copy()
    return cast(list[dict[str, Any]], _to_json_safe(tail_df.to_dict(orient="records")))


def _build_stress_delta_summary(details_df: pd.DataFrame) -> dict[str, Any] | None:
    relevant_cols = [
        str(col)
        for col in details_df.columns
        if any(marker in _normalize_column_name(str(col)) for marker in _STRESS_DELTA_MARKERS)
    ]
    if not relevant_cols:
        return None
    # Keep output stable even if upstream dataframe column order changes.
    relevant_cols = sorted(relevant_cols, key=_normalize_column_name)
    numeric_subset = details_df[relevant_cols].select_dtypes(include="number")
    if numeric_subset.empty:
        return {"columns": relevant_cols, "summary": {}}
    summary: dict[str, dict[str, float]] = {}
    for col in numeric_subset.columns:
        series = pd.to_numeric(numeric_subset[col], errors="coerce").dropna()
        if series.empty:
            continue
        summary[str(col)] = {
            "mean": float(series.mean()),
            "min": float(series.min()),
            "max": float(series.max()),
        }
    return {"columns": relevant_cols, "summary": summary}


def _manifest_highlights(manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    if manifest is None:
        return {}
    highlights: dict[str, Any] = {}
    run_name = manifest.get("run_name")
    if run_name is not None:
        highlights["run_name"] = run_name
    seed = manifest.get("seed")
    if seed is not None:
        highlights["seed"] = seed
    cli_args = manifest.get("cli_args")
    if isinstance(cli_args, Mapping):
        # Keep this compact and avoid leaking any key-like values.
        for key in ("output", "benchmark", "config", "n_sims", "horizon_months"):
            value = cli_args.get(key)
            if value is not None:
                highlights[f"cli_{key}"] = value
    return highlights


def _redact_sensitive(text: str, *, secrets: Sequence[str]) -> str:
    redacted = text
    for secret in secrets:
        if isinstance(secret, str) and secret:
            redacted = redacted.replace(secret, _REDACTION_TOKEN)
    redacted = re.sub(
        r"\bbearer\b\s+[A-Za-z0-9._~+/\-]+=*",
        _REDACTION_TOKEN,
        redacted,
        flags=re.IGNORECASE,
    )
    redacted = re.sub(
        r"\bauthorization\b\s*:\s*[^,;\n]+",
        _REDACTION_TOKEN,
        redacted,
        flags=re.IGNORECASE,
    )
    redacted = re.sub(
        r"(api_?key|token|credential)s?\s*[=:]\s*[^,\s]+",
        _REDACTION_TOKEN,
        redacted,
        flags=re.IGNORECASE,
    )
    redacted = re.sub(
        r"(credentials|config)\s*=\s*\{[^}]*\}",
        _REDACTION_TOKEN,
        redacted,
        flags=re.IGNORECASE,
    )
    redacted = re.sub(
        r"['\"]?(api_?key|authorization|bearer|token)['\"]?\s*:\s*['\"][^'\"]*['\"]",
        _REDACTION_TOKEN,
        redacted,
        flags=re.IGNORECASE,
    )
    return redacted


def _sanitize_error_message(exc: Exception, *, secrets: Sequence[str]) -> str:
    cleaned = _redact_sensitive(str(exc), secrets=secrets)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > _MAX_ERROR_MESSAGE_LEN:
        cleaned = cleaned[: _MAX_ERROR_MESSAGE_LEN - 3] + "..."
    return cleaned or "unknown error"


def _is_tracing_enabled(tracing_enabled: bool | None) -> bool:
    if tracing_enabled is not None:
        return tracing_enabled
    return bool(os.getenv("LANGSMITH_API_KEY", "").strip())


def _extract_response_text(response: Any) -> str:
    content = getattr(response, "content", None)
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        joined = " ".join(part.strip() for part in chunks if part.strip()).strip()
        if joined:
            return joined
    return str(response).strip()


def explain_results_details(
    details_df: pd.DataFrame,
    manifest: Mapping[str, Any] | None = None,
    *,
    combination: str | int | None = None,
    questions: Sequence[str] | str | None = None,
    llm_config: LLMProviderConfig | None = None,
    tracing_enabled: bool | None = None,
) -> tuple[str, str | None, dict[str, Any]]:
    """Return an explain-results payload for a summary/details dataframe.

    Parameters
    ----------
    details_df
        Results details table (typically the Summary sheet).
    manifest
        Optional run manifest payload.
    combination
        Optional sweep combination label to bind metrics and analysis to.

    Returns
    -------
    tuple[str, str | None, dict[str, Any]]
        ``(text, trace_url, payload_dict)``.
    """

    if not isinstance(details_df, pd.DataFrame):
        raise TypeError("details_df must be a pandas DataFrame")

    selection = select_portfolio_total(details_df, (), combination=combination)
    is_withheld = selection.status in {"ambiguous", "missing_combination"} or (
        combination is not None and not selection.is_resolved
    )
    if is_withheld:
        withheld_category, reason, withheld_text = _withheld_explanation_details(
            selection, combination
        )
        withheld_analysis_output: dict[str, Any] = {
            "rows": int(details_df.shape[0]),
            "columns": [str(col) for col in details_df.columns.tolist()],
            "manifest_highlights": _manifest_highlights(manifest),
            "combination_status": selection.status,
            "available_combinations": list(selection.available_combinations),
        }
        if selection.combination is not None:
            withheld_analysis_output["combination"] = selection.combination
        withheld_payload: dict[str, Any] = {
            "analysis_output": withheld_analysis_output,
            "metric_catalog": {},
            "trace_url": None,
            "status": "withheld",
            "error_category": withheld_category,
            "combination": selection.combination,
            "available_combinations": list(selection.available_combinations),
            "withheld_reason": reason,
        }
        full_text = _with_disclaimer(withheld_text)
        extra_fields: dict[str, Any] = {
            "rows": withheld_analysis_output["rows"],
            "columns": len(withheld_analysis_output["columns"]),
            "withheld_reason": reason,
        }
        if selection.combination is not None:
            extra_fields["combination"] = selection.combination
        try:
            record_fleet_event(
                FleetContext(
                    operation="result-explanation",
                    run_id=str(_manifest_highlights(manifest).get("run_name") or uuid4().hex),
                    provider=llm_config.provider_name if llm_config is not None else None,
                    model=(
                        effective_model_name(
                            llm_config.provider_name,
                            llm_config.model_name,
                        )
                        if llm_config is not None
                        else None
                    ),
                    status="withheld" if os.getenv("LANGSMITH_API_KEY") else "no_secret",
                    error_category=withheld_category,
                    config_hash=(
                        config_fingerprint(
                            {
                                "provider": llm_config.provider_name,
                                "model": effective_model_name(
                                    llm_config.provider_name,
                                    llm_config.model_name,
                                ),
                            }
                        )
                        if llm_config is not None
                        else None
                    ),
                    seed=_manifest_highlights(manifest).get("seed"),
                    metric_delta=None,
                    dashboard_surface="results-details",
                    prompt_hash=None,
                    output_hash=hash_reference(full_text),
                    artifact_ref=_manifest_cli_output_ref(manifest),
                    validation_status="withheld",
                    extra=extra_fields,
                )
            )
        except Exception:
            logger.warning("Failed to record result-explanation fleet event", exc_info=True)
        return full_text, None, withheld_payload

    resolved_combination = selection.combination if selection.is_resolved else None
    scoped_df = (
        filter_summary_combination(details_df, resolved_combination)
        if resolved_combination is not None
        else details_df
    )

    analysis_output: dict[str, Any] = {
        "rows": int(scoped_df.shape[0]),
        "columns": [str(col) for col in scoped_df.columns.tolist()],
        "basic_statistics": _build_basic_statistics(scoped_df),
        "tail_sample_rows": _build_tail_samples(scoped_df),
        "key_quantiles": _build_quantiles(scoped_df),
        "manifest_highlights": _manifest_highlights(manifest),
        "stress_delta_summary": _build_stress_delta_summary(scoped_df),
    }
    if resolved_combination is not None:
        analysis_output["combination"] = resolved_combination
    metric_catalog = _build_metric_catalog(scoped_df, combination=resolved_combination)
    payload: dict[str, Any] = {
        "analysis_output": analysis_output,
        "metric_catalog": metric_catalog,
        "trace_url": None,
        "status": "success",
        "error_category": None,
    }
    if resolved_combination is not None:
        payload["combination"] = resolved_combination

    prompt_input: dict[str, Any] = {
        "analysis_output": analysis_output,
        "metric_catalog": metric_catalog,
    }
    if resolved_combination is not None:
        prompt_input["combination"] = resolved_combination

    fleet_extra: dict[str, Any] = {
        "rows": analysis_output["rows"],
        "columns": len(analysis_output["columns"]),
    }
    if resolved_combination is not None:
        fleet_extra["combination"] = resolved_combination

    config = llm_config
    effective_model = (
        effective_model_name(config.provider_name, config.model_name)
        if config is not None
        else None
    )
    if config is None:
        # Keep this deterministic for direct calls without dashboard wiring.
        text = (
            "LLM configuration is required to generate a result explanation. "
            f"Prepared payload for {analysis_output['rows']} rows."
        )
        try:
            record_fleet_event(
                FleetContext(
                    operation="result-explanation",
                    run_id=str(_manifest_highlights(manifest).get("run_name") or uuid4().hex),
                    status="no_secret",
                    seed=_manifest_highlights(manifest).get("seed"),
                    metric_delta=_extract_metric_delta(analysis_output),
                    dashboard_surface="results-details",
                    artifact_ref=_manifest_cli_output_ref(manifest),
                    validation_status="prepared",
                    extra=fleet_extra,
                )
            )
        except Exception:
            logger.warning("Failed to record result-explanation fleet event", exc_info=True)
        return _with_disclaimer(text), None, payload

    api_key = config.credentials.get("api_key", "")
    request_id = uuid4().hex
    trace_url: str | None = None
    trace_id: str | None = None
    started = time.perf_counter()
    status = "success"
    error_category: str | None = None
    prompt_hash: str | None = None
    output_hash: str | None = None

    try:
        prompt = build_result_explanation_prompt(prompt_input, questions=questions)
        prompt_hash = hash_reference(prompt)
        llm = create_llm(config)
        use_tracing = _is_tracing_enabled(tracing_enabled)
        tracing_cm = (
            langsmith_tracing_context(
                name="portable-alpha-result-explanation",
                project_name="portable-alpha-explain-results",
                tags=["explain_results"],
                metadata={
                    "request_id": request_id,
                    "provider": config.provider_name,
                    "model": effective_model,
                },
            )
            if use_tracing
            else nullcontext()
        )
        with tracing_cm as run:
            response = llm.invoke(prompt)
        text = _extract_response_text(response)
        output_hash = hash_reference(text)
        if use_tracing:
            trace_id, trace_url = resolve_trace_reference(run)
            payload["trace_url"] = trace_url
    except Exception as exc:  # pragma: no cover - behavior validated by tests
        safe_error = _sanitize_error_message(exc, secrets=[api_key])
        text = f"Failed to generate explanation: {safe_error}"
        payload["error"] = safe_error
        payload["status"] = "error"
        payload["error_category"] = (
            "missing_extra" if isinstance(exc, ModuleNotFoundError) else type(exc).__name__
        )
        status = "error"
        error_category = type(exc).__name__
        trace_url = None
    finally:
        try:
            record_fleet_event(
                FleetContext(
                    operation="result-explanation",
                    run_id=str(_manifest_highlights(manifest).get("run_name") or request_id),
                    provider=config.provider_name,
                    model=effective_model,
                    trace_id=trace_id,
                    trace_url=trace_url,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    status=status if os.getenv("LANGSMITH_API_KEY") else "no_secret",
                    error_category=error_category,
                    config_hash=config_fingerprint(
                        {"provider": config.provider_name, "model": effective_model}
                    ),
                    seed=_manifest_highlights(manifest).get("seed"),
                    metric_delta=_extract_metric_delta(analysis_output),
                    dashboard_surface="results-details",
                    prompt_hash=prompt_hash,
                    output_hash=output_hash,
                    artifact_ref=_manifest_cli_output_ref(manifest),
                    validation_status="generated" if status == "success" else "failed",
                    extra=fleet_extra,
                )
            )
        except Exception:
            logger.warning("Failed to record result-explanation fleet event", exc_info=True)
    return _with_disclaimer(text), trace_url, payload


def _extract_metric_delta(analysis_output: Mapping[str, Any]) -> float | None:
    stress_summary = analysis_output.get("stress_delta_summary")
    if not isinstance(stress_summary, Mapping):
        return None
    summary = stress_summary.get("summary")
    if not isinstance(summary, Mapping):
        return None
    values: list[float] = []
    for item in summary.values():
        if isinstance(item, Mapping):
            mean = item.get("mean")
            if isinstance(mean, (int, float)):
                values.append(float(mean))
    if not values:
        return None
    return max(values, key=abs)


def _manifest_cli_output_ref(manifest: Mapping[str, Any] | None) -> str | None:
    cli_output = _manifest_highlights(manifest).get("cli_output")
    if cli_output in (None, ""):
        return None
    return str(cli_output)
