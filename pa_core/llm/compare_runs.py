"""Run-to-run comparison helpers for Results page LLM panel."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

import pandas as pd

from pa_core.contracts import (
    SUMMARY_BREACH_PROB_COLUMN,
    SUMMARY_CVAR_COLUMN,
    SUMMARY_SHEET_NAME,
    SUMMARY_TE_COLUMN,
    SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
    select_portfolio_total_metrics,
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
    if not isinstance(prior_manifest, Mapping):
        return None
    artifact_paths = prior_manifest.get("artifact_paths")
    output = artifact_paths.get("output") if isinstance(artifact_paths, Mapping) else None
    if not isinstance(output, str) or not output.strip():
        cli_args = prior_manifest.get("cli_args")
        if not isinstance(cli_args, Mapping):
            return None
        output = cli_args.get("output")
    if not isinstance(output, str) or not output.strip():
        return None

    output_path = Path(output).expanduser()
    if not output_path.is_absolute() and manifest_path is not None:
        output_path = manifest_path.expanduser().parent / output_path
    return output_path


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


def build_metric_catalog(summary_df: pd.DataFrame) -> dict[str, float]:
    """Extract compact metrics used by compare/explain output."""

    if not isinstance(summary_df, pd.DataFrame):
        raise TypeError("summary_df must be a pandas DataFrame")

    metric_columns = (
        SUMMARY_TE_COLUMN,
        SUMMARY_TRACKING_ERROR_LEGACY_COLUMN,
        SUMMARY_CVAR_COLUMN,
        SUMMARY_BREACH_PROB_COLUMN,
    )
    return select_portfolio_total_metrics(summary_df, metric_columns)


def _heuristic_compare_text(
    *,
    config_diff: str,
    metrics_a: Mapping[str, float],
    metrics_b: Mapping[str, float],
    questions: str,
) -> str:
    deltas: list[str] = []
    for key in sorted(set(metrics_a) & set(metrics_b)):
        old = metrics_b[key]
        new = metrics_a[key]
        delta = new - old
        deltas.append(f"- {key}: prior={old:.4%}, current={new:.4%}, delta={delta:+.4%}")

    delta_block = "\n".join(deltas) if deltas else "- No shared numeric metrics found."
    return (
        "Run-to-run comparison summary:\n"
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
    metrics_a = build_metric_catalog(current_summary)
    metrics_b = build_metric_catalog(prior_summary)

    prompt = build_comparison_prompt(
        item_a={"config_diff": config_diff, "metric_catalog": metrics_a, "label": "current"},
        item_b={"metric_catalog": metrics_b, "label": "prior"},
        questions=questions,
    )
    text = _heuristic_compare_text(
        config_diff=config_diff,
        metrics_a=metrics_a,
        metrics_b=metrics_b,
        questions=questions,
    )

    trace_url: str | None = None
    trace_id: str | None = None
    status = "success"
    error_category: str | None = None
    started = time.perf_counter()
    trace_provider = (
        provider_config.provider_name if provider_config is not None else provider_name or "openai"
    )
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
    )
    try:
        record_fleet_event(
            FleetContext(
                operation="run-comparison",
                run_id=str((current_manifest or {}).get("run_name") or uuid4().hex),
                provider=trace_provider,
                model=(provider_config.model_name if provider_config is not None else model_name),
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
                extra={
                    "prior_manifest_path": str(prior_manifest_path) if prior_manifest_path else None
                },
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
]
