"""Config patch chain helpers for wizard config chat."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import yaml

from pa_core.llm.config_patch import (
    ConfigPatch,
    ConfigPatchValidationError,
    allowed_wizard_schema,
    empty_patch,
    validate_patch_dict,
)
from pa_core.llm.langsmith_fleet import (
    FleetContext,
    config_fingerprint,
    hash_reference,
    record_fleet_event,
)
from pa_core.llm.provider import LLMProviderConfig, effective_model_name

logger = logging.getLogger(__name__)

# Synthetic opt-in smoke fixture: minimal wizard snapshot and instruction.
CONFIG_CHAT_SMOKE_CURRENT_CONFIG: dict[str, Any] = {"n_simulations": 1000}
CONFIG_CHAT_SMOKE_INSTRUCTION = "increase simulations to 5000"
CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET: dict[str, Any] = {"n_simulations": 5000}

# Provider requests use a user/human turn so Anthropic payloads keep nonempty messages.
CONFIG_PATCH_LLM_MESSAGE_SPEC: tuple[tuple[str, str], ...] = (("human", "{prompt}"),)

_PROVIDER_EDIT_HEURISTIC_RISK_FLAGS: frozenset[str] = frozenset(
    {
        "heuristic_noop",
        "heuristic_inferred_breach_target",
        "llm_fallback_heuristic",
        "missing_extra",
        "missing_key",
        "llm_unavailable",
    }
)

_langsmith_tracing_context: Callable[..., Any] | None
_resolve_trace_reference: Callable[[Any], tuple[str | None, str | None]] | None
_resolve_trace_url: Callable[[Any], str | None] | None

try:
    from pa_core.llm.tracing import langsmith_tracing_context as _langsmith_tracing_context
    from pa_core.llm.tracing import resolve_trace_reference as _resolve_trace_reference
    from pa_core.llm.tracing import resolve_trace_url as _resolve_trace_url
except ImportError:  # pragma: no cover - defensive import fallback
    _langsmith_tracing_context = None
    _resolve_trace_reference = None
    _resolve_trace_url = None

_DEFAULT_SAFETY_RULES: tuple[str, ...] = (
    "Do not include secrets or credentials.",
    "Do not request workflow edits.",
    "Do not request file writes.",
)

_CHAIN_TOP_LEVEL_KEYS: tuple[str, ...] = ("patch", "summary", "risk_flags")
_TRACE_META_KEYS: tuple[str, ...] = (
    "trace_url",
    "langsmith_trace_url",
    "trace_id",
    "run_id",
    "run",
    "trace",
    "callback",
    "callbacks",
    "langsmith",
    "trace_info",
)


@dataclass(frozen=True)
class ConfigPatchChainResult:
    """Validated and normalized chain result payload."""

    patch: ConfigPatch
    summary: str
    risk_flags: list[str]
    unknown_output_keys: list[str]
    status: str = "accepted"
    error: dict[str, Any] | None = None
    risk_flags_detail: dict[str, list[str]] = field(default_factory=dict)
    rejected_patch_keys: list[str] | None = None
    rejected_patch_paths: list[str] | None = None
    trace_url: str | None = None


def build_config_patch_prompt(
    *,
    current_config: Mapping[str, Any],
    instruction: str,
    safety_rules: Sequence[str] | None = None,
) -> str:
    """Build a config-chat prompt with snapshot, schema, and safety constraints."""

    if not isinstance(current_config, Mapping):
        raise TypeError("current_config must be a mapping")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")

    rules = list(safety_rules or _DEFAULT_SAFETY_RULES)
    schema = allowed_wizard_schema()
    return (
        "You are generating a wizard config patch.\n"
        "Return strict JSON with keys: patch, summary, risk_flags.\n"
        "Put scalar replacements in patch.set and include only the requested changes.\n\n"
        f"Current config snapshot:\n{json.dumps(dict(current_config), sort_keys=True, indent=2)}\n\n"
        f"Allowed schema (key -> type):\n{json.dumps(schema, sort_keys=True, indent=2)}\n\n"
        f"Safety rules:\n{json.dumps(rules, ensure_ascii=True, indent=2)}\n\n"
        f"Instruction:\n{instruction.strip()}"
    )


def parse_chain_output(raw_output: str | Mapping[str, Any]) -> ConfigPatchChainResult:
    """Parse and validate chain output into a normalized result."""

    payload = _coerce_output_mapping(raw_output)
    unknown_keys = sorted(set(payload) - set(_CHAIN_TOP_LEVEL_KEYS))
    if unknown_keys:
        payload = {key: value for key, value in payload.items() if key in _CHAIN_TOP_LEVEL_KEYS}

    patch_payload = payload.get("patch", {})
    validation_error: dict[str, Any] | None = None
    rejected_patch_keys: list[str] = []
    rejected_patch_paths: list[str] = []
    status = "accepted"
    try:
        patch = validate_patch_dict(patch_payload)
    except ConfigPatchValidationError as exc:
        status = "rejected"
        patch = empty_patch()
        rejected_patch_keys = list(exc.unknown_keys or [])
        rejected_patch_paths = list(exc.unknown_paths or [])
        validation_error = _build_validation_error(exc)
    summary = str(payload.get("summary", "")).strip()
    risk_flags = _normalize_risk_flags(payload.get("risk_flags", []))
    risk_flags_detail: dict[str, list[str]] = {}
    if unknown_keys and "stripped_unknown_output_keys" not in risk_flags:
        risk_flags.append("stripped_unknown_output_keys")
    if unknown_keys:
        risk_flags_detail["unknown_keys"] = list(unknown_keys)
    if rejected_patch_keys:
        risk_flags_detail["rejected_patch_keys"] = list(rejected_patch_keys)
    if status == "rejected" and "rejected_unknown_patch_fields" not in risk_flags:
        risk_flags.append("rejected_unknown_patch_fields")
    return ConfigPatchChainResult(
        patch=patch,
        summary=summary,
        risk_flags=risk_flags,
        unknown_output_keys=unknown_keys,
        status=status,
        error=validation_error,
        risk_flags_detail=risk_flags_detail,
        rejected_patch_keys=rejected_patch_keys,
        rejected_patch_paths=rejected_patch_paths,
    )


def run_config_patch_chain(
    *,
    current_config: Mapping[str, Any],
    instruction: str,
    invoke_llm: Callable[[str], str | Mapping[str, Any]],
    provider_name: str | None = None,
    model_name: str | None = None,
) -> ConfigPatchChainResult:
    """Run config patch chain and attach LangSmith trace URL when enabled."""

    if not callable(invoke_llm):
        raise TypeError("invoke_llm must be callable")

    prompt = build_config_patch_prompt(current_config=current_config, instruction=instruction)
    fleet_model = effective_model_name(provider_name, model_name) if provider_name else model_name

    trace_id: str | None = None
    trace_url: str | None = None
    started = time.perf_counter()
    status = "success"
    error_category: str | None = None

    def emit_fleet_record(
        *,
        record_status: str,
        record_error_category: str | None = None,
        normalized_output: str | Mapping[str, Any] | None = None,
        validation_status: str | None = None,
        risk_flags: list[str] | None = None,
        unknown_output_keys: list[str] | None = None,
    ) -> None:
        try:
            record_fleet_event(
                FleetContext(
                    operation="config-patch",
                    provider=provider_name,
                    model=fleet_model,
                    trace_id=trace_id,
                    trace_url=trace_url,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    status=record_status if os.getenv("LANGSMITH_API_KEY") else "no_secret",
                    error_category=record_error_category,
                    config_hash=config_fingerprint(current_config),
                    dashboard_surface="config-chat",
                    prompt_hash=hash_reference(prompt),
                    output_hash=(
                        hash_reference(normalized_output) if normalized_output is not None else None
                    ),
                    validation_status=validation_status,
                    extra={
                        "risk_flags": risk_flags or [],
                        "unknown_output_keys": unknown_output_keys or [],
                    },
                )
            )
        except Exception:
            logger.warning("Failed to record config-patch-chain fleet event", exc_info=True)

    if _langsmith_enabled() and _langsmith_tracing_context is not None:
        tracing_context = _langsmith_tracing_context(
            name="config-patch",
            project_name="portable-alpha-config-chat",
            tags=("wizard", "config-chat"),
            metadata={
                "provider": provider_name or "unknown",
                "model": fleet_model or "unknown",
            },
        )
    else:
        tracing_context = nullcontext()
    run: Any = None
    try:
        with tracing_context as run:
            raw_output = invoke_llm(prompt)
    except Exception as exc:
        if _langsmith_enabled() and run is not None:
            trace_id, trace_url = _resolve_run_trace(run)
        status = "error"
        error_category = type(exc).__name__
        emit_fleet_record(
            record_status=status,
            record_error_category=error_category,
            validation_status="failed",
        )
        raise

    normalized_output, extracted_trace_url = _split_trace_metadata(raw_output)
    if _langsmith_enabled():
        if run is not None:
            trace_id, trace_url = _resolve_run_trace(run)
        if trace_url is None:
            trace_url = extracted_trace_url
    try:
        result = parse_chain_output(normalized_output)
    except Exception as exc:
        emit_fleet_record(
            record_status="error",
            record_error_category=type(exc).__name__,
            validation_status="failed",
        )
        raise
    if result.status == "rejected":
        status = "validation_failed"
        error_category = (result.error or {}).get("kind", "validation_error")
    emit_fleet_record(
        record_status=status,
        record_error_category=error_category,
        normalized_output=normalized_output,
        validation_status=result.status,
        risk_flags=list(result.risk_flags),
        unknown_output_keys=list(result.unknown_output_keys),
    )
    return replace(result, trace_url=trace_url)


def extract_llm_answer_text(response: Any) -> str:
    """Extract answer text from an LLM response, excluding thinking/non-text blocks."""

    if response is None:
        return ""
    if isinstance(response, str):
        return response.strip()

    text_attr = getattr(response, "text", None)
    if isinstance(text_attr, str):
        return text_attr.strip()
    if callable(text_attr):
        text_value = text_attr()
        if isinstance(text_value, str):
            return text_value.strip()

    if hasattr(response, "content"):
        content = response.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, (list, tuple)):
            parts: list[str] = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, Mapping):
                    if block.get("type") == "text":
                        block_text = block.get("text")
                        if isinstance(block_text, str):
                            parts.append(block_text)
                elif getattr(block, "type", None) == "text":
                    block_text = getattr(block, "text", None)
                    if isinstance(block_text, str):
                        parts.append(block_text)
            return "".join(parts).strip()
        if content is None:
            return ""
        return str(content).strip()

    return str(response).strip()


def invoke_config_patch_llm(prompt: str, *, provider_config: LLMProviderConfig) -> str:
    """Send the Config Chat prompt as a user turn and return the model's text."""

    from langchain_core.prompts import ChatPromptTemplate

    from pa_core.llm.provider import create_llm

    llm = create_llm(provider_config)
    chain = ChatPromptTemplate.from_messages(list(CONFIG_PATCH_LLM_MESSAGE_SPEC)) | llm
    response = chain.invoke({"prompt": prompt})
    return extract_llm_answer_text(response)


def build_config_patch_invoke_llm(
    provider_config: LLMProviderConfig,
) -> Callable[[str], str]:
    """Build the production Config Chat invoke callable without wizard heuristics."""

    def _invoke(prompt: str) -> str:
        return invoke_config_patch_llm(prompt, provider_config=provider_config)

    return _invoke


def run_config_patch_provider_chain(
    *,
    current_config: Mapping[str, Any],
    instruction: str,
    provider_config: LLMProviderConfig,
) -> ConfigPatchChainResult:
    """Run ``run_config_patch_chain`` through the production provider invoke callable."""

    return run_config_patch_chain(
        current_config=current_config,
        instruction=instruction,
        invoke_llm=build_config_patch_invoke_llm(provider_config),
        provider_name=provider_config.provider_name,
        model_name=effective_model_name(
            provider_config.provider_name,
            provider_config.model_name,
        ),
    )


def assert_exact_provider_config_chat_patch(
    result: ConfigPatchChainResult,
    *,
    expected_patch_set: Mapping[str, Any] | None = None,
) -> None:
    """Fail unless the provider produced the exact normalized patch for the smoke edit."""

    expected = dict(expected_patch_set or CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET)
    if result.status != "accepted":
        raise AssertionError(
            f"expected accepted provider patch, got status={result.status!r} error={result.error!r}"
        )
    heuristic_flags = [
        flag for flag in result.risk_flags if flag in _PROVIDER_EDIT_HEURISTIC_RISK_FLAGS
    ]
    if heuristic_flags:
        raise AssertionError(
            f"heuristic or fallback output is not a provider edit: {heuristic_flags!r}"
        )
    if "heuristic" in result.summary.lower():
        raise AssertionError(f"heuristic summary is not a provider edit: {result.summary!r}")
    if result.patch.set != expected:
        raise AssertionError(
            f"expected normalized patch set {expected!r}, got {dict(result.patch.set)!r}"
        )
    if result.patch.merge or result.patch.remove:
        raise AssertionError(
            "expected only patch.set for the smoke edit, "
            f"got merge={dict(result.patch.merge)!r} remove={list(result.patch.remove)!r}"
        )


def _coerce_output_mapping(raw_output: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(raw_output, Mapping):
        return dict(raw_output)
    if isinstance(raw_output, str):
        text = raw_output.strip()
        if not text:
            raise ValueError("chain output must be a non-empty mapping payload")
        fenced = re.fullmatch(
            r"```(?:json|yaml|yml)?[ \t]*\r?\n(.*?)\r?\n```",
            text,
            re.IGNORECASE | re.DOTALL,
        )
        if fenced is not None:
            text = fenced.group(1).strip()
        try:
            parsed_json = json.loads(text)
        except json.JSONDecodeError:
            parsed_json = None
        if isinstance(parsed_json, Mapping):
            return dict(parsed_json)
        parsed_yaml = yaml.safe_load(text)
        if isinstance(parsed_yaml, Mapping):
            return dict(parsed_yaml)
    raise ValueError("chain output must be a mapping or JSON object string")


def _normalize_risk_flags(raw_flags: Any) -> list[str]:
    if raw_flags is None:
        return []
    if not isinstance(raw_flags, list):
        return [str(raw_flags)]
    normalized: list[str] = []
    seen: set[str] = set()
    for flag in raw_flags:
        text = str(flag).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        normalized.append(text)
    return normalized


def _build_validation_error(exc: ConfigPatchValidationError) -> dict[str, Any]:
    error: dict[str, Any] = {
        "kind": "validation_error",
        "message": str(exc),
        "unknown_keys": list(exc.unknown_keys or []),
        "unknown_paths": list(exc.unknown_paths or []),
    }
    if exc.field_name is not None:
        error["field_name"] = exc.field_name
    if exc.expected_type is not None:
        error["expected_type"] = exc.expected_type
    if exc.actual_type is not None:
        error["actual_type"] = exc.actual_type
    return error


def _langsmith_enabled() -> bool:
    return _langsmith_tracing_context is not None and bool(os.getenv("LANGSMITH_API_KEY"))


def _resolve_run_trace(run: Any) -> tuple[str | None, str | None]:
    if run is None:
        return None, None
    if _resolve_trace_reference is not None:
        return _resolve_trace_reference(run)
    if _resolve_trace_url is None:
        return None, None
    try:
        return None, _resolve_trace_url(run)
    except Exception:
        logger.warning("Unable to resolve LangSmith trace URL", exc_info=False)
        return None, None


def _split_trace_metadata(raw_output: Any) -> tuple[str | Mapping[str, Any], str | None]:
    if isinstance(raw_output, Mapping):
        payload_dict = dict(raw_output)
        trace_url = _extract_trace_from_mapping(payload_dict)
        return payload_dict, trace_url
    if (
        isinstance(raw_output, tuple)
        and len(raw_output) == 2
        and isinstance(raw_output[0], (str, Mapping))
    ):
        payload = raw_output[0]
        trace_url = _extract_trace_candidate(raw_output[1])
        if isinstance(payload, Mapping):
            payload_dict = dict(payload)
            trace_from_payload = _extract_trace_from_mapping(payload_dict)
            return payload_dict, trace_from_payload or trace_url
        return payload, trace_url
    return raw_output, None


def _extract_trace_from_mapping(payload: dict[str, Any]) -> str | None:
    direct_url = payload.pop("trace_url", None)
    if isinstance(direct_url, str) and direct_url.strip():
        return direct_url.strip()

    alt_url = payload.pop("langsmith_trace_url", None)
    if isinstance(alt_url, str) and alt_url.strip():
        return alt_url.strip()

    for key in _TRACE_META_KEYS:
        if key in ("trace_url", "langsmith_trace_url"):
            continue
        if key not in payload:
            continue
        candidate = payload.pop(key)
        resolved = _extract_trace_candidate(candidate)
        if resolved:
            return resolved
    return None


def _extract_trace_candidate(candidate: Any) -> str | None:
    if candidate is None:
        return None
    if isinstance(candidate, Mapping):
        for key in ("trace_url", "url", "run_url", "trace_id", "run_id", "run", "trace"):
            if key not in candidate:
                continue
            resolved = _extract_trace_candidate(candidate[key])
            if resolved:
                return resolved
        for value in candidate.values():
            resolved = _extract_trace_candidate(value)
            if resolved:
                return resolved
        return None
    if isinstance(candidate, (list, tuple)):
        for item in candidate:
            resolved = _extract_trace_candidate(item)
            if resolved:
                return resolved
        return None
    if _resolve_trace_url is None:
        return None
    return _resolve_trace_url(candidate)


__all__ = [
    "CONFIG_CHAT_SMOKE_CURRENT_CONFIG",
    "CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET",
    "CONFIG_CHAT_SMOKE_INSTRUCTION",
    "CONFIG_PATCH_LLM_MESSAGE_SPEC",
    "ConfigPatchChainResult",
    "assert_exact_provider_config_chat_patch",
    "build_config_patch_invoke_llm",
    "build_config_patch_prompt",
    "extract_llm_answer_text",
    "invoke_config_patch_llm",
    "parse_chain_output",
    "run_config_patch_chain",
    "run_config_patch_provider_chain",
]
