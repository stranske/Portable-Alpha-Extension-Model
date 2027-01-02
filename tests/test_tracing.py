"""Targeted tests for langsmith_tracing_context usage forms."""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import json
import os
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tests.conftest import (
    _has_cached_langsmith_client,
    _isolate_langsmith_tracing_state_ctx,
    disable_langsmith_sdk_tracing,
    flush_langsmith_client,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _langsmith_pin_from_pyproject() -> str:
    project = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    for requirement in project["optional-dependencies"]["llm"]:
        if requirement.startswith("langsmith=="):
            return requirement.split("==", 1)[1]
    raise AssertionError("langsmith pin missing from llm extra")


def _langsmith_pin_from_lock() -> str:
    for line in (_REPO_ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("langsmith=="):
            return stripped.split("==", 1)[1]
    raise AssertionError("langsmith pin missing from requirements.lock")


def _supports_live_trace_sdk(version: str) -> bool:
    """Keep the opt-in acceptance gate tied to the reviewed optional-extra pin."""
    return version == _langsmith_pin_from_pyproject()


def _live_trace_acceptance_unknown_reason() -> str | None:
    if os.getenv("PAEM_LIVE_TRACE_ACCEPTANCE") != "1":
        return "synthetic trace creation/retrieval was not explicitly enabled"
    if not os.getenv("LANGSMITH_API_KEY"):
        return "authenticated retrieval is unavailable"
    try:
        version = importlib.metadata.version("langsmith")
    except importlib.metadata.PackageNotFoundError:
        return "optional LangSmith SDK is unavailable"
    if not _supports_live_trace_sdk(version):
        return "installed SDK differs from the reviewed optional-extra pin"
    return None


def _synthetic_trace_receipt_block_reason(
    *,
    captured: dict[str, Any],
    remote_id: str,
    events: list[Any],
    url: str | None,
    payload: dict[str, Any],
) -> str | None:
    if not captured.get("id") or not events or not url:
        return "the same synthetic invocation did not produce a usable SDK trace reference"
    for event in events:
        if event.trace_id != captured["id"]:
            return "fleet trace_id does not match captured run id"
        if payload.get("trace_url") != event.trace_url or event.trace_url != url:
            return "trace URL references do not match"
    if str(remote_id) != captured["id"]:
        return "retrieved run id does not match captured id"
    return None


def _write_synthetic_trace_receipt(path: Path, *, verdict: str, **fields: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"verdict": verdict, **fields}, indent=2))


def _capture_sdk_run_identity(run: Any, captured: dict[str, Any]) -> None:
    if run is None:
        captured["id"] = None
        return
    captured["id"] = str(run.id)
    session_id = getattr(run, "session_id", None)
    if session_id:
        captured["project_id"] = str(session_id)
    project_name = getattr(run, "session_name", None)
    parent = getattr(run, "parent_run", None)
    while not project_name and parent is not None:
        project_name = getattr(parent, "session_name", None)
        parent = getattr(parent, "parent_run", None)
    if project_name:
        captured["project_name"] = project_name
    captured["start_time"] = run.start_time.isoformat()


def test_langsmith_pins_match_pyproject_lock_and_install() -> None:
    expected = _langsmith_pin_from_pyproject()
    assert _langsmith_pin_from_lock() == expected
    try:
        installed = importlib.metadata.version("langsmith")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("langsmith is not installed in this environment")
    assert installed == expected


def test_live_trace_gate_accepts_reviewed_optional_extra_pin() -> None:
    pin = _langsmith_pin_from_pyproject()
    assert _supports_live_trace_sdk(pin)
    assert not _supports_live_trace_sdk("0.16.2")
    assert not _supports_live_trace_sdk("0.10.15")


def test_live_trace_acceptance_unknown_before_network_access(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PAEM_LIVE_TRACE_ACCEPTANCE", raising=False)
    monkeypatch.setenv("LANGSMITH_API_KEY", "offline-key")
    assert _live_trace_acceptance_unknown_reason() is not None

    monkeypatch.setenv("PAEM_LIVE_TRACE_ACCEPTANCE", "1")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert _live_trace_acceptance_unknown_reason() is not None

    monkeypatch.setenv("LANGSMITH_API_KEY", "offline-key")
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda _name: "0.10.15",
    )
    assert _live_trace_acceptance_unknown_reason() is not None


def test_synthetic_trace_receipt_rejects_local_fleet_mismatch_before_retrieval() -> None:
    captured = {"id": "captured-run"}
    event = SimpleNamespace(
        trace_id="fleet-run",
        trace_url="https://smith.langchain.com/r/fleet-run",
    )
    payload = {"trace_url": event.trace_url}
    reason = _synthetic_trace_receipt_block_reason(
        captured=captured,
        remote_id="captured-run",
        events=[event],
        url=event.trace_url,
        payload=payload,
    )
    assert reason == "fleet trace_id does not match captured run id"


def test_synthetic_trace_receipt_rejects_later_fleet_event_mismatch() -> None:
    captured = {"id": "captured-run"}
    first = SimpleNamespace(
        trace_id="captured-run",
        trace_url="https://smith.langchain.com/r/captured-run",
    )
    second = SimpleNamespace(
        trace_id="other-run",
        trace_url="https://smith.langchain.com/r/other-run",
    )
    payload = {"trace_url": first.trace_url}
    reason = _synthetic_trace_receipt_block_reason(
        captured=captured,
        remote_id="captured-run",
        events=[first, second],
        url=first.trace_url,
        payload=payload,
    )
    assert reason == "fleet trace_id does not match captured run id"


def test_langsmith_tracing_env_cache_must_clear_after_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langsmith.utils")
    from langsmith import utils as ls_utils

    ls_utils.get_env_var.cache_clear()
    try:
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
        assert ls_utils.tracing_is_enabled() is False

        monkeypatch.setenv("LANGSMITH_TRACING", "true")
        monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
        assert ls_utils.tracing_is_enabled() is False

        ls_utils.get_env_var.cache_clear()
        assert ls_utils.tracing_is_enabled() is True
    finally:
        ls_utils.get_env_var.cache_clear()


def test_flush_langsmith_client_closes_cached_clients_when_fresh_client_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langsmith")
    from langsmith import run_trees
    from langsmith._internal import _context
    from langsmith.client import Client

    closed: list[str] = []
    cached = SimpleNamespace(close=lambda **kwargs: closed.append("cached"))
    monkeypatch.setattr(run_trees, "_CLIENT", cached)
    monkeypatch.setattr(_context, "_GLOBAL_CLIENT", None)
    monkeypatch.setattr(_context, "_CLIENT", SimpleNamespace(get=lambda: None))
    monkeypatch.setattr(
        Client, "__init__", lambda self, *args, **kwargs: (_ for _ in ()).throw(OSError())
    )

    flush_langsmith_client()
    assert closed == ["cached"]
    assert run_trees._CLIENT is None
    assert _context._GLOBAL_CLIENT is None


def test_flush_langsmith_client_does_not_instantiate_fresh_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("langsmith")
    from langsmith import run_trees
    from langsmith._internal import _context
    from langsmith.client import Client

    instantiated: list[bool] = []
    monkeypatch.setattr(run_trees, "_CLIENT", None)
    monkeypatch.setattr(_context, "_GLOBAL_CLIENT", None)
    monkeypatch.setattr(_context, "_CLIENT", SimpleNamespace(get=lambda: None))
    monkeypatch.setattr(
        Client,
        "__init__",
        lambda self, *args, **kwargs: instantiated.append(True),
    )

    flush_langsmith_client()
    assert instantiated == []


def test_flush_langsmith_client_warns_on_close_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("langsmith")
    from langsmith import run_trees
    from langsmith._internal import _context

    failing_client = SimpleNamespace(close=lambda **kwargs: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(run_trees, "_CLIENT", failing_client)
    monkeypatch.setattr(_context, "_GLOBAL_CLIENT", None)
    monkeypatch.setattr(_context, "_CLIENT", SimpleNamespace(get=lambda: None))
    monkeypatch.setattr(
        "langsmith.client.Client",
        lambda *args, **kwargs: SimpleNamespace(close=lambda timeout=10: None),
    )

    with pytest.warns(UserWarning, match="failed to close a LangSmith client"):
        flush_langsmith_client()


def test_has_cached_langsmith_client_warns_on_unexpected_context_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_run_trees = SimpleNamespace(_CLIENT=None)
    fake_context = SimpleNamespace(
        _GLOBAL_CLIENT=None,
        _CLIENT=SimpleNamespace(get=lambda: (_ for _ in ()).throw(LookupError("unset"))),
    )
    monkeypatch.setitem(sys.modules, "langsmith.run_trees", fake_run_trees)
    monkeypatch.setitem(sys.modules, "langsmith._internal._context", fake_context)
    assert _has_cached_langsmith_client() is False

    fake_context._CLIENT = SimpleNamespace(get=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.warns(UserWarning, match="could not inspect LangSmith context client"):
        assert _has_cached_langsmith_client() is False

    fake_context._CLIENT = SimpleNamespace(get=lambda: object())
    assert _has_cached_langsmith_client() is True


def test_isolate_langsmith_tracing_state_clears_and_restores_for_unmarked_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pa_core.llm.tracing as tracing

    closed: list[str] = []
    cached = SimpleNamespace(close=lambda **kwargs: closed.append("cached"))
    fake_run_trees = SimpleNamespace(_CLIENT=None)
    fake_context = SimpleNamespace(
        _GLOBAL_CLIENT=None,
        _CLIENT=SimpleNamespace(get=lambda: None, set=lambda _v: None),
    )
    fake_internal = SimpleNamespace(_context=fake_context)
    fake_langsmith = SimpleNamespace(run_trees=fake_run_trees, _internal=fake_internal)

    monkeypatch.setenv("LANGSMITH_API_KEY", "preexisting-key")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING", "true")
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", False)
    monkeypatch.setitem(sys.modules, "langsmith", fake_langsmith)
    monkeypatch.setitem(sys.modules, "langsmith.run_trees", fake_run_trees)
    monkeypatch.setitem(sys.modules, "langsmith._internal", fake_internal)
    monkeypatch.setitem(sys.modules, "langsmith._internal._context", fake_context)

    unmarked_request = SimpleNamespace(node=SimpleNamespace(get_closest_marker=lambda _name: None))
    with _isolate_langsmith_tracing_state_ctx(unmarked_request):
        assert "LANGSMITH_API_KEY" not in os.environ
        assert "LANGSMITH_TRACING" not in os.environ
        assert "LANGSMITH_TRACING_V2" not in os.environ
        assert "LANGCHAIN_TRACING" not in os.environ
        assert "LANGCHAIN_API_KEY" not in os.environ
        assert "LANGCHAIN_TRACING_V2" not in os.environ

        os.environ["LANGSMITH_API_KEY"] = "mutated-during-test"
        os.environ["LANGCHAIN_API_KEY"] = "leaked-during-test"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        tracing._LANGSMITH_ENABLED = True
        fake_run_trees._CLIENT = cached

    assert os.environ.get("LANGSMITH_API_KEY") == "preexisting-key"
    assert os.environ.get("LANGSMITH_TRACING") == "true"
    assert os.environ.get("LANGSMITH_TRACING_V2") == "true"
    assert os.environ.get("LANGCHAIN_TRACING") == "true"
    assert "LANGCHAIN_API_KEY" not in os.environ
    assert "LANGCHAIN_TRACING_V2" not in os.environ
    assert tracing._LANGSMITH_ENABLED is False
    assert closed == ["cached"]
    assert fake_run_trees._CLIENT is None


def test_isolate_langsmith_tracing_state_preserves_env_for_live_llm_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pa_core.llm.tracing as tracing

    closed: list[str] = []
    cached = SimpleNamespace(close=lambda **kwargs: closed.append("cached"))
    fake_run_trees = SimpleNamespace(_CLIENT=cached)
    fake_context = SimpleNamespace(
        _GLOBAL_CLIENT=None,
        _CLIENT=SimpleNamespace(get=lambda: None, set=lambda _v: None),
    )
    fake_internal = SimpleNamespace(_context=fake_context)
    fake_langsmith = SimpleNamespace(run_trees=fake_run_trees, _internal=fake_internal)

    monkeypatch.setenv("LANGSMITH_API_KEY", "live-key")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_TRACING_V2", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING", "true")
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", False)
    monkeypatch.setitem(sys.modules, "langsmith", fake_langsmith)
    monkeypatch.setitem(sys.modules, "langsmith.run_trees", fake_run_trees)
    monkeypatch.setitem(sys.modules, "langsmith._internal", fake_internal)
    monkeypatch.setitem(sys.modules, "langsmith._internal._context", fake_context)

    live_request = SimpleNamespace(
        node=SimpleNamespace(
            get_closest_marker=lambda name: (
                SimpleNamespace(name=name) if name == "live_llm" else None
            )
        )
    )
    with _isolate_langsmith_tracing_state_ctx(live_request):
        assert os.environ.get("LANGSMITH_API_KEY") == "live-key"
        assert os.environ.get("LANGSMITH_TRACING") == "true"
        assert os.environ.get("LANGSMITH_TRACING_V2") == "true"
        assert os.environ.get("LANGCHAIN_TRACING") == "true"
        os.environ["LANGCHAIN_API_KEY"] = "live-session-key"
        tracing._LANGSMITH_ENABLED = True

    assert os.environ.get("LANGSMITH_API_KEY") == "live-key"
    assert os.environ.get("LANGSMITH_TRACING") == "true"
    assert "LANGCHAIN_API_KEY" not in os.environ
    assert tracing._LANGSMITH_ENABLED is False
    assert closed == []
    assert fake_run_trees._CLIENT is cached


def test_capture_sdk_run_identity_records_session_id() -> None:
    from datetime import datetime, timezone
    from uuid import uuid4

    captured: dict[str, Any] = {}
    session_id = uuid4()
    _capture_sdk_run_identity(
        SimpleNamespace(
            id=uuid4(),
            session_id=session_id,
            session_name="portable-alpha-explain-results",
            start_time=datetime.now(timezone.utc),
        ),
        captured,
    )
    assert captured["project_id"] == str(session_id)


def test_synthetic_trace_receipt_rejects_mismatched_retrieval_id() -> None:
    captured = {"id": "same-run"}
    event = SimpleNamespace(trace_id="same-run", trace_url="https://smith.langchain.com/r/same-run")
    payload = {"trace_url": event.trace_url}
    reason = _synthetic_trace_receipt_block_reason(
        captured=captured,
        remote_id="different-run",
        events=[event],
        url=event.trace_url,
        payload=payload,
    )
    assert reason is not None

    assert (
        _synthetic_trace_receipt_block_reason(
            captured=captured,
            remote_id="same-run",
            events=[event],
            url="https://smith.langchain.com/r/wrong",
            payload=payload,
        )
        is not None
    )


def test_langsmith_tracing_context_without_as_executes_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracing = importlib.import_module("pa_core.llm.tracing")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)

    executed = False
    with tracing.langsmith_tracing_context():
        executed = True

    assert executed is True


def test_langsmith_tracing_context_with_as_yields_none_and_executes_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracing = importlib.import_module("pa_core.llm.tracing")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)

    executed = False
    with tracing.langsmith_tracing_context() as context_value:
        executed = True

    assert executed is True
    assert context_value is None


def test_named_context_yields_created_sdk_run(fake_langsmith_run):
    from pa_core.llm.tracing import langsmith_tracing_context, resolve_trace_reference

    with langsmith_tracing_context(
        name="synthetic", tags=["offline"], metadata={"test": True}
    ) as run:
        assert run is fake_langsmith_run.run
        assert fake_langsmith_run.active is run
        assert resolve_trace_reference(run) == (run.id, run.url)
    assert fake_langsmith_run.active is None


def test_reference_requires_created_run_identity():
    from pa_core.llm.tracing import resolve_trace_reference

    assert resolve_trace_reference("local-request-uuid") == (None, None)
    assert resolve_trace_reference(SimpleNamespace(url="https://example.test/fabricated")) == (
        None,
        None,
    )


def test_reference_resolution_failure_is_nonfatal(caplog: pytest.LogCaptureFixture):
    import logging

    from pa_core.llm.tracing import resolve_trace_reference

    class BrokenRun:
        id = "sdk-run"

        def get_url(self):
            raise RuntimeError("backend unavailable")

    with caplog.at_level(logging.WARNING):
        assert resolve_trace_reference(BrokenRun()) == ("sdk-run", None)
    assert "Unable to resolve trace URL via get_url" in caplog.text


async def _retrieve_captured_run(client, captured):
    """Retrieve only the captured invocation using its actual project identity."""
    project_id = captured.get("project_id")
    if not project_id:
        project_name = captured.get("project_name")
        if not project_name:
            raise ValueError("captured run has no project identity")
        project = await client.aread_project(project_name=project_name)
        project_id = str(project.id)
    return await client.runs.retrieve(
        run_id=captured["id"],
        project_id=str(project_id),
        start_time=captured["start_time"],
        selects=["ID"],
    )


def test_offline_synthetic_trace_receipt_with_fake_retrieval(
    monkeypatch,
    fake_langsmith_run,
    socket_connect_guard,
    tmp_path,
):
    """Offline SDK double: correlate capture, fake retrieval, and receipt checks under tmp_path."""
    from unittest.mock import AsyncMock

    import pandas as pd

    from pa_core.llm import result_explain
    from pa_core.llm.provider import LLMProviderConfig

    captured: dict[str, Any] = {}

    class SyntheticInvocation:
        def invoke(self, prompt):
            from langsmith import run_helpers

            _capture_sdk_run_identity(run_helpers.get_current_run_tree(), captured)
            return SimpleNamespace(content="Synthetic trace correlation acceptance probe.")

    monkeypatch.setattr(result_explain, "create_llm", lambda config: SyntheticInvocation())
    events: list[Any] = []
    monkeypatch.setattr(result_explain, "record_fleet_event", events.append)

    _, url, payload = result_explain.explain_results_details(
        pd.DataFrame({"monthly_TE": [0.01]}),
        llm_config=LLMProviderConfig(
            provider_name="openai", credentials={"api_key": "unused-synthetic"}
        ),
        tracing_enabled=True,
    )
    expected = SimpleNamespace(id=captured["id"])
    client = SimpleNamespace(
        aread_project=AsyncMock(return_value=SimpleNamespace(id="resolved-project-id")),
        runs=SimpleNamespace(retrieve=AsyncMock(return_value=expected)),
    )
    remote = asyncio.run(_retrieve_captured_run(client, captured))
    evidence = tmp_path / "trace-offline-acceptance.json"
    reason = _synthetic_trace_receipt_block_reason(
        captured=captured,
        remote_id=str(remote.id),
        events=events,
        url=url,
        payload=payload,
    )
    assert reason is None
    _write_synthetic_trace_receipt(
        evidence,
        verdict="PASS",
        synthetic=True,
        sdk_version=_langsmith_pin_from_pyproject(),
        invoked_run_id=captured["id"],
        retrieved_run_id=str(remote.id),
        trace_url=url,
        payload_trace_url=payload["trace_url"],
        fleet_trace_id=events[0].trace_id,
    )
    receipt = json.loads(evidence.read_text())
    assert receipt["verdict"] == "PASS"
    assert captured["project_name"] == "portable-alpha-explain-results"
    assert captured["start_time"]
    client.aread_project.assert_awaited_once_with(project_name="portable-alpha-explain-results")
    assert client.runs.retrieve.await_args.kwargs["project_id"] == "resolved-project-id"
    assert client.runs.retrieve.await_args.kwargs["start_time"] == captured["start_time"]
    assert client.runs.retrieve.await_args.kwargs["run_id"] == captured["id"]
    assert socket_connect_guard[0] == []


def test_offline_synthetic_trace_receipt_on_locked_sdk(
    monkeypatch,
    request,
    socket_connect_guard,
    tmp_path,
):
    """Offline locked SDK: capture a real RunTree, retrieve via fake client, no network."""
    try:
        pinned = _langsmith_pin_from_pyproject()
        installed = importlib.metadata.version("langsmith")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("langsmith is not installed in this environment")
    if installed != pinned:
        pytest.skip(f"langsmith {installed} != pinned {pinned}")

    from unittest.mock import AsyncMock

    import pandas as pd
    from langsmith import utils as ls_utils
    from langsmith.client import Client

    from pa_core.llm import result_explain
    from pa_core.llm.provider import LLMProviderConfig

    def _offline_langsmith_request(self, method, pathname, **kwargs):
        raise ls_utils.LangSmithError(f"offline locked-sdk test blocked {method} {pathname}")

    def _offline_construct_run_url(self, *, run, **kwargs):
        run_id = getattr(run, "id", None)
        if run_id is None:
            raise ls_utils.LangSmithError("offline locked-sdk test missing run id")
        return f"https://smith.langchain.com/r/{run_id}"

    monkeypatch.setattr(Client, "request_with_retries", _offline_langsmith_request)
    monkeypatch.setattr(Client, "_construct_run_url", _offline_construct_run_url)

    tracing = importlib.import_module("pa_core.llm.tracing")
    monkeypatch.setattr(tracing, "_LANGSMITH_ENABLED", None)
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "offline-locked-sdk")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    # LangSmith caches TRACING env lookups; prior tests may have pinned false.
    ls_utils.get_env_var.cache_clear()

    captured: dict[str, Any] = {}

    class SyntheticInvocation:
        def invoke(self, prompt):
            from langsmith import run_helpers

            _capture_sdk_run_identity(run_helpers.get_current_run_tree(), captured)
            return SimpleNamespace(content="Synthetic trace correlation acceptance probe.")

    monkeypatch.setattr(result_explain, "create_llm", lambda config: SyntheticInvocation())
    events: list[Any] = []
    monkeypatch.setattr(result_explain, "record_fleet_event", events.append)

    try:
        _, url, payload = result_explain.explain_results_details(
            pd.DataFrame({"monthly_TE": [0.01]}),
            llm_config=LLMProviderConfig(
                provider_name="openai", credentials={"api_key": "unused-synthetic"}
            ),
            tracing_enabled=True,
        )
        local_reason = _synthetic_trace_receipt_block_reason(
            captured=captured,
            remote_id=str(captured.get("id") or ""),
            events=events,
            url=url,
            payload=payload,
        )
        assert local_reason is None, local_reason
        if not captured.get("project_id") and not captured.get("project_name"):
            pytest.fail("captured run has no project identity")
        expected = SimpleNamespace(id=captured["id"])
        client = SimpleNamespace(
            aread_project=AsyncMock(return_value=SimpleNamespace(id="resolved-project-id")),
            runs=SimpleNamespace(retrieve=AsyncMock(return_value=expected)),
        )
        remote = asyncio.run(_retrieve_captured_run(client, captured))
        evidence = tmp_path / "trace-offline-locked-sdk-acceptance.json"
        reason = _synthetic_trace_receipt_block_reason(
            captured=captured,
            remote_id=str(remote.id),
            events=events,
            url=url,
            payload=payload,
        )
        assert reason is None
        _write_synthetic_trace_receipt(
            evidence,
            verdict="PASS",
            synthetic=True,
            sdk_version=installed,
            invoked_run_id=captured["id"],
            retrieved_run_id=str(remote.id),
            trace_url=url,
            payload_trace_url=payload["trace_url"],
            fleet_trace_id=events[0].trace_id,
        )
        receipt = json.loads(evidence.read_text())
        assert receipt["verdict"] == "PASS"
        assert captured["project_name"] == "portable-alpha-explain-results"
        assert captured["start_time"]
        client.aread_project.assert_awaited_once_with(project_name="portable-alpha-explain-results")
        assert client.runs.retrieve.await_args.kwargs["start_time"] == captured["start_time"]
        assert client.runs.retrieve.await_args.kwargs["run_id"] == captured["id"]
        assert socket_connect_guard[0] == []
    finally:
        disable_langsmith_sdk_tracing(monkeypatch, request)
        flush_langsmith_client()


def test_live_trace_writes_unknown_receipt_before_skip_without_sdk(
    monkeypatch,
    tmp_path,
):
    evidence = tmp_path / "trace-live-acceptance.json"
    monkeypatch.setenv("PAEM_LIVE_TRACE_ACCEPTANCE", "1")
    monkeypatch.setenv("LANGSMITH_API_KEY", "offline-key")
    monkeypatch.setenv("PAEM_LIVE_TRACE_EVIDENCE", str(evidence))
    real_version = importlib.metadata.version

    def version(name: str) -> str:
        if name == "langsmith":
            raise importlib.metadata.PackageNotFoundError()
        return real_version(name)

    monkeypatch.setattr(importlib.metadata, "version", version)

    with pytest.raises(pytest.skip.Exception, match="UNKNOWN"):
        test_authorized_synthetic_trace_live_retrieval(monkeypatch, tmp_path)

    assert json.loads(evidence.read_text())["verdict"] == "UNKNOWN"


@pytest.mark.live_llm
def test_authorized_synthetic_trace_live_retrieval(monkeypatch, tmp_path):
    """Opt-in only: create a synthetic invocation and retrieve that exact SDK run."""
    evidence = Path(
        os.getenv("PAEM_LIVE_TRACE_EVIDENCE", str(tmp_path / "trace-live-acceptance.json"))
    )

    def unknown(reason: str) -> None:
        _write_synthetic_trace_receipt(evidence, verdict="UNKNOWN", reason=reason)
        pytest.skip("UNKNOWN: " + reason)

    reason = _live_trace_acceptance_unknown_reason()
    if reason is not None:
        unknown(reason)

    try:
        from langsmith import Client, run_helpers
    except ImportError:
        unknown("optional LangSmith SDK is unavailable")

    import pandas as pd

    from pa_core.llm import result_explain
    from pa_core.llm.provider import LLMProviderConfig

    version = importlib.metadata.version("langsmith")
    captured: dict[str, Any] = {}
    events: list[Any] = []

    class SyntheticInvocation:
        def invoke(self, prompt):
            _capture_sdk_run_identity(run_helpers.get_current_run_tree(), captured)
            return SimpleNamespace(content="Synthetic trace correlation acceptance probe.")

    monkeypatch.setattr(result_explain, "create_llm", lambda config: SyntheticInvocation())
    monkeypatch.setattr(result_explain, "record_fleet_event", events.append)
    _, url, payload = result_explain.explain_results_details(
        pd.DataFrame({"monthly_TE": [0.01]}),
        llm_config=LLMProviderConfig(
            provider_name="openai", credentials={"api_key": "unused-synthetic"}
        ),
        tracing_enabled=True,
    )
    local_reason = _synthetic_trace_receipt_block_reason(
        captured=captured,
        remote_id=str(captured.get("id") or ""),
        events=events,
        url=url,
        payload=payload,
    )
    if local_reason is not None:
        if (
            local_reason
            == "the same synthetic invocation did not produce a usable SDK trace reference"
        ):
            unknown("local trace reference mismatch: " + local_reason)
        _write_synthetic_trace_receipt(evidence, verdict="FAIL", reason=local_reason)
        pytest.fail("local trace reference mismatch: " + local_reason)
    if not captured.get("project_id") and not captured.get("project_name"):
        unknown("captured run has no project identity")
    try:
        remote = asyncio.run(_retrieve_captured_run(Client(), captured))
    except Exception as exc:
        unknown("same-invocation retrieval unavailable: " + type(exc).__name__)
    receipt_reason = _synthetic_trace_receipt_block_reason(
        captured=captured,
        remote_id=str(remote.id),
        events=events,
        url=url,
        payload=payload,
    )
    assert receipt_reason is None, receipt_reason
    _write_synthetic_trace_receipt(
        evidence,
        verdict="PASS",
        synthetic=True,
        sdk_version=version,
        invoked_run_id=captured["id"],
        retrieved_run_id=str(remote.id),
        trace_url=url,
        payload_trace_url=payload["trace_url"],
        fleet_trace_id=events[0].trace_id,
    )


def test_telemetry_exit_failure_preserves_original_operation_error(fake_langsmith_run):
    from pa_core.llm.tracing import langsmith_tracing_context

    fake_langsmith_run.fail_on = "exit"
    with pytest.raises(ValueError, match="original operation"):
        with langsmith_tracing_context(name="synthetic"):
            raise ValueError("original operation")


def test_smithdb_retrieval_uses_captured_project_id():
    from unittest.mock import AsyncMock

    expected = SimpleNamespace(id="same-run")
    client = SimpleNamespace(
        aread_project=AsyncMock(),
        runs=SimpleNamespace(retrieve=AsyncMock(return_value=expected)),
    )
    captured = {
        "id": "same-run",
        "project_id": "actual-project-id",
        "project_name": "not-the-environment-default",
        "start_time": "2026-11-12T00:00:00+00:00",
    }
    assert asyncio.run(_retrieve_captured_run(client, captured)) is expected
    client.aread_project.assert_not_awaited()
    client.runs.retrieve.assert_awaited_once_with(
        run_id="same-run",
        project_id="actual-project-id",
        start_time=captured["start_time"],
        selects=["ID"],
    )


def test_smithdb_retrieval_resolves_captured_project_name():
    from unittest.mock import AsyncMock

    client = SimpleNamespace(
        aread_project=AsyncMock(return_value=SimpleNamespace(id="resolved-id")),
        runs=SimpleNamespace(retrieve=AsyncMock()),
    )
    captured = {
        "id": "same-run",
        "project_name": "actual-project",
        "start_time": "2026-11-12T00:00:00+00:00",
    }
    asyncio.run(_retrieve_captured_run(client, captured))
    client.aread_project.assert_awaited_once_with(project_name="actual-project")
    assert client.runs.retrieve.await_args.kwargs["project_id"] == "resolved-id"
    assert client.runs.retrieve.await_args.kwargs["run_id"] == "same-run"


def test_smithdb_retrieval_does_not_guess_project():
    from unittest.mock import AsyncMock

    client = SimpleNamespace(aread_project=AsyncMock(), runs=SimpleNamespace(retrieve=AsyncMock()))
    with pytest.raises(ValueError, match="no project identity"):
        asyncio.run(_retrieve_captured_run(client, {"id": "same-run"}))
    client.aread_project.assert_not_awaited()
    client.runs.retrieve.assert_not_awaited()
