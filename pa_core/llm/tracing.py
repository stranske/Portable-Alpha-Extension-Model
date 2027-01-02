"""Tracing helpers for optional LangSmith integration."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator, Literal, Mapping, Sequence
from urllib.parse import quote

logger = logging.getLogger(__name__)

DEFAULT_LANGSMITH_TRACE_BASE_URL = "https://smith.langchain.com/r/"
_LANGSMITH_ENABLED: bool | None = None


def _is_nonempty(value: str | None) -> bool:
    return bool(value and value.strip())


def _langsmith_tracing_allowed() -> bool:
    # The SDK can create a local RunTree while remote tracing is disabled.
    # Such an object must not become a dashboard link to an unpublished run.
    for flag in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        value = os.getenv(flag)
        if value is not None:
            return value.strip().lower() in {"true", "1"}
    return True


def langsmith_tracing_configured() -> bool:
    """Read whether the app or SDK is configured to trace via the environment."""
    if _langsmith_tracing_allowed() and _is_nonempty(os.getenv("LANGSMITH_API_KEY")):
        return True

    # LangChain can enable tracing independently. The SDK checks V2 flags
    # before legacy flags and skips blank values in either namespace.
    for flag in (
        "LANGSMITH_TRACING_V2",
        "LANGCHAIN_TRACING_V2",
        "LANGSMITH_TRACING",
        "LANGCHAIN_TRACING",
    ):
        value = os.getenv(flag)
        if _is_nonempty(value):
            return value == "true"
    return False


def maybe_enable_langsmith_tracing() -> bool:
    """Enable LangSmith-related env defaults when API key is present."""

    if not _langsmith_tracing_allowed():
        return False
    global _LANGSMITH_ENABLED
    api_key = os.getenv("LANGSMITH_API_KEY")
    if not _is_nonempty(api_key):
        _LANGSMITH_ENABLED = False
        return False

    if not _is_nonempty(os.getenv("LANGCHAIN_API_KEY")):
        os.environ["LANGCHAIN_API_KEY"] = str(api_key).strip()
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    _LANGSMITH_ENABLED = True
    return True


@contextmanager
def _optional_trace_lifecycle(trace_cm: Any) -> Iterator[Any]:
    """Keep optional telemetry failures separate from operation failures."""
    try:
        run = trace_cm.__enter__()
    except Exception:
        logger.warning("Unable to enter optional trace context", exc_info=False)
        yield None
        return
    try:
        yield run
    except BaseException as operation_error:
        try:
            trace_cm.__exit__(type(operation_error), operation_error, operation_error.__traceback__)
        except Exception:
            logger.warning("Unable to close optional trace context", exc_info=False)
        # Telemetry must neither replace nor suppress the original operation error.
        raise
    else:
        try:
            trace_cm.__exit__(None, None, None)
        except Exception:
            logger.warning("Unable to close optional trace context", exc_info=False)


@contextmanager
def langsmith_tracing_context(
    *,
    name: str | None = None,
    run_type: Literal["retriever", "llm", "tool", "chain", "embedding", "prompt", "parser"] = (
        "chain"
    ),
    inputs: Mapping[str, Any] | None = None,
    project_name: str | None = None,
    tags: Sequence[str] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Iterator[Any]:
    """Yield a tracing context when LangSmith is configured.

    When `LANGSMITH_API_KEY` is unset or empty, this is a no-op context manager.
    LangSmith SDK imports are deferred until context entry. The optional LLM
    extra pins langsmith 0.18.3: run_helpers.trace(name, ...) enters an actual
    RunTree and makes it the parent of nested traced invocations. Read its id
    and get_url(); tracing_context alone only sets context and yields no run.
    SDK source: https://github.com/langchain-ai/langsmith-sdk/blob/v0.18.3/python/langsmith/run_helpers.py
    Local core-only environments may omit the SDK; then this yields None.
    """

    if not maybe_enable_langsmith_tracing():
        yield
        return

    try:
        from langsmith import run_helpers
    except ImportError:
        yield None
        return

    # Trend-compatible path: explicit run object for callers that need URL extraction.
    if name:
        try:
            trace_cm = run_helpers.trace(
                name,
                run_type=run_type,
                inputs=dict(inputs or {}),
                metadata=dict(metadata or {}),
                project_name=project_name,
                tags=list(tags or []),
            )
        except Exception:
            logger.warning("Failed to start LangSmith trace context", exc_info=False)
            yield None
            return
        with _optional_trace_lifecycle(trace_cm) as run:
            yield run
        return

    # Lightweight path used by Portable dashboard features.
    context_kwargs: dict[str, Any] = {"enabled": True}
    if project_name:
        context_kwargs["project_name"] = project_name
    if tags:
        context_kwargs["tags"] = list(tags)
    if metadata:
        context_kwargs["metadata"] = dict(metadata)

    with _optional_trace_lifecycle(run_helpers.tracing_context(**context_kwargs)):
        yield None


def resolve_trace_url(trace: str | Any | None, *, base_url: str | None = None) -> str | None:
    """Resolve a trace URL from an id string or LangSmith-like run object."""

    if trace is None:
        return None

    if isinstance(trace, str):
        if not _is_nonempty(trace):
            return None
        clean_trace_id = quote(trace.strip(), safe="")
        raw_base = (
            base_url or os.getenv("LANGSMITH_TRACE_BASE_URL") or DEFAULT_LANGSMITH_TRACE_BASE_URL
        )
        clean_base = raw_base.rstrip("/")
        return f"{clean_base}/{clean_trace_id}"

    if hasattr(trace, "url"):
        url_attr = getattr(trace, "url")
        if isinstance(url_attr, str) and _is_nonempty(url_attr):
            return url_attr.strip()
        if callable(url_attr):
            try:
                value = url_attr()
            except Exception:
                logger.warning(
                    "Unable to resolve trace URL via url callable",
                    exc_info=False,
                )
                value = None
            if isinstance(value, str) and _is_nonempty(value):
                return value.strip()
        if url_attr is None and not any(
            callable(getattr(trace, method_name, None))
            for method_name in ("get_url", "get_run_url")
        ):
            return None

    for method_name in ("get_url", "get_run_url"):
        method = getattr(trace, method_name, None)
        if not callable(method):
            continue
        try:
            value = method()
        except Exception:
            logger.warning(
                "Unable to resolve trace URL via %s",
                method_name,
                exc_info=False,
            )
            value = None
        if isinstance(value, str) and _is_nonempty(value):
            return value.strip()

    return None


def resolve_trace_reference(run: Any | None) -> tuple[str | None, str | None]:
    """Read identity/link from a created SDK run, never from a request UUID.

    URL construction is the run object's responsibility. This only confirms the
    local SDK identity; authenticated retrieval is a separate acceptance gate.
    """
    if run is None or isinstance(run, str):
        return None, None
    try:
        raw_id = getattr(run, "id", None)
        run_id = str(raw_id).strip() if raw_id is not None else ""
        if not run_id:
            return None, None
        return run_id, resolve_trace_url(run)
    except Exception:
        logger.warning("Unable to resolve SDK trace reference", exc_info=False)
        return None, None


__all__ = [
    "langsmith_tracing_configured",
    "langsmith_tracing_context",
    "maybe_enable_langsmith_tracing",
    "resolve_trace_url",
    "resolve_trace_reference",
]
