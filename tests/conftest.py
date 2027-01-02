"""Shared test fixtures and utilities for test dependency setup.

This module provides utilities to eliminate code duplication in test module setup.
Rather than manually manipulating sys.path and sys.modules in individual test files,
tests should use these shared utilities or rely on proper PYTHONPATH setup.
"""

import os
import re
import runpy
import shutil
import socket
import subprocess
import sys
import venv
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict

import pytest

PACKAGING_SOURCE_FILES = ("pyproject.toml", "README.md", "LICENSE")
PACKAGING_SOURCE_DIRS = ("pa_core", "archive", "scripts", "dashboard", "data", "templates")
PACKAGING_IGNORED_NAMES = (
    "build",
    "dist",
    "*.egg-info",
    "__pycache__",
    "*.pyc",
    ".pytest_cache",
    ".venv",
    "venv",
)


def venv_python(venv_dir: Path) -> Path:
    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    exe = "python.exe" if os.name == "nt" else "python"
    return bin_dir / exe


def create_venv_with_pip(venv_dir: Path) -> tuple[Path, list[str]]:
    """Create a fresh virtualenv and return its interpreter plus a pip argv prefix.

    Hosted acceptance runners on some macOS builds see ``ensurepip`` die with
    SIGABRT when creating nested test venvs. Fall back to seeding pip from the
    launching interpreter, matching ``scripts/runner_lib/acceptance_gate.py``.
    """
    try:
        venv.EnvBuilder(with_pip=True).create(venv_dir)
        python = venv_python(venv_dir)
        return python, [str(python), "-m", "pip"]
    except (OSError, subprocess.SubprocessError):
        shutil.rmtree(venv_dir, ignore_errors=True)
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
            check=True,
        )
        python = venv_python(venv_dir)
        return python, [sys.executable, "-m", "pip", "--python", str(python)]


@pytest.fixture
def stage_packaging_source() -> Callable[[Path, Path], Path]:
    """Give each packaging subprocess its own setuptools output tree.

    Parallel pip builds otherwise share the checkout's build/lib directory and
    can delete one another's intermediate files under pytest-xdist.
    """

    def stage(source_root: Path, destination: Path) -> Path:
        destination.mkdir(parents=True)
        for name in PACKAGING_SOURCE_FILES:
            shutil.copy2(source_root / name, destination / name)
        ignore = shutil.ignore_patterns(*PACKAGING_IGNORED_NAMES)
        for name in PACKAGING_SOURCE_DIRS:
            shutil.copytree(source_root / name, destination / name, ignore=ignore)
        return destination

    return stage


@pytest.fixture
def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def dashboard_module_loader(project_root: Path):
    """Factory fixture for loading dashboard modules via runpy.

    This replaces the common pattern of:
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root))
        module = runpy.run_path("dashboard/pages/1_Asset_Library.py", run_name="test_module")

    Usage:
        def test_something(dashboard_module_loader):
            module = dashboard_module_loader("dashboard/pages/1_Asset_Library.py")
            logger = module["logger"]
    """

    def _load_module(module_path: str, run_name: str = "test_module") -> Dict[str, Any]:
        """Load a dashboard module using runpy with proper path setup."""
        # Temporarily add project root to sys.path if not already there
        root_str = str(project_root)
        path_added = False
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
            path_added = True

        try:
            return runpy.run_path(module_path, run_name=run_name)
        finally:
            # Clean up sys.path if we added to it
            if path_added:
                sys.path.remove(root_str)

    return _load_module


def ensure_pa_core_importable() -> None:
    """Ensure pa_core module is importable without manual sys.path manipulation.

    This function should be used instead of manual module setup patterns.
    However, the preferred approach is to use proper PYTHONPATH setup
    when running tests (e.g., PYTHONPATH=$PWD python -m pytest).
    """
    project_root = Path(__file__).resolve().parents[1]
    root_str = str(project_root)

    if root_str not in sys.path:
        sys.path.insert(0, root_str)


ensure_pa_core_importable()


_LANGSMITH_ISOLATED_ENV_VARS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
)


def _clear_langsmith_env_cache() -> None:
    """Clear LangSmith's cached env lookups when langsmith.utils is loaded."""
    ls_utils = sys.modules.get("langsmith.utils")
    get_env_var = getattr(ls_utils, "get_env_var", None)
    cache_clear = getattr(get_env_var, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()


def _has_cached_langsmith_client() -> bool:
    """Return True when loaded LangSmith modules currently hold a cached client."""
    run_trees = sys.modules.get("langsmith.run_trees")
    if run_trees is not None and getattr(run_trees, "_CLIENT", None) is not None:
        return True
    context = sys.modules.get("langsmith._internal._context")
    if context is not None:
        if getattr(context, "_GLOBAL_CLIENT", None) is not None:
            return True
        client_var = getattr(context, "_CLIENT", None)
        getter = getattr(client_var, "get", None)
        if callable(getter):
            try:
                if getter() is not None:
                    return True
            except LookupError:
                return False
            except Exception:
                warnings.warn(
                    "_has_cached_langsmith_client could not inspect LangSmith context client",
                    UserWarning,
                    stacklevel=2,
                )
                return False
    return False


def disable_langsmith_sdk_tracing(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    """Disable process-wide LangSmith/LangChain tracing for network-free tests."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    try:
        from langsmith import utils as ls_utils
        from langsmith._internal import _context

        monkeypatch.setattr(_context, "_GLOBAL_TRACING_ENABLED", False)
        token = _context._TRACING_ENABLED.set(False)
        ls_utils.get_env_var.cache_clear()

        def _restore_tracing_context() -> None:
            _context._TRACING_ENABLED.reset(token)
            ls_utils.get_env_var.cache_clear()

        request.addfinalizer(_restore_tracing_context)
    except ImportError:
        pass


def flush_langsmith_client() -> None:
    """Drain, stop, and clear cached LangSmith clients before network-free tests."""
    try:
        from langsmith import run_trees
        from langsmith._internal import _context
    except ImportError:
        return

    try:
        seen: set[int] = set()
        clients: list[Any] = []

        def _remember(candidate: Any) -> None:
            if candidate is None:
                return
            key = id(candidate)
            if key in seen:
                return
            seen.add(key)
            clients.append(candidate)

        for candidate in (
            run_trees._CLIENT,
            _context._GLOBAL_CLIENT,
            _context._CLIENT.get(),
        ):
            _remember(candidate)
    except Exception:
        warnings.warn(
            "flush_langsmith_client could not discover LangSmith clients",
            UserWarning,
            stacklevel=2,
        )
        return

    for client in clients:
        try:
            client.close(timeout=10)
        except Exception:
            warnings.warn(
                "flush_langsmith_client failed to close a LangSmith client",
                UserWarning,
                stacklevel=2,
            )

    run_trees._CLIENT = None
    _context._GLOBAL_CLIENT = None
    if hasattr(_context._CLIENT, "set"):
        _context._CLIENT.set(None)


@contextmanager
def _isolate_langsmith_tracing_state_ctx(request: pytest.FixtureRequest):
    """Core isolation lifecycle for ``_isolate_langsmith_tracing_state``."""
    is_live_llm = request.node.get_closest_marker("live_llm") is not None
    saved_env = {name: os.environ.get(name) for name in _LANGSMITH_ISOLATED_ENV_VARS}
    tracing_mod = sys.modules.get("pa_core.llm.tracing")
    had_tracing_flag = tracing_mod is not None and hasattr(tracing_mod, "_LANGSMITH_ENABLED")
    saved_tracing_flag = getattr(tracing_mod, "_LANGSMITH_ENABLED", None)

    if not is_live_llm:
        for name in _LANGSMITH_ISOLATED_ENV_VARS:
            os.environ.pop(name, None)
        _clear_langsmith_env_cache()

    try:
        yield
    finally:
        if not is_live_llm and _has_cached_langsmith_client():
            flush_langsmith_client()
        for name, value in saved_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        tracing_mod = sys.modules.get("pa_core.llm.tracing")
        if tracing_mod is not None and hasattr(tracing_mod, "_LANGSMITH_ENABLED"):
            tracing_mod._LANGSMITH_ENABLED = saved_tracing_flag if had_tracing_flag else None
        _clear_langsmith_env_cache()


@pytest.fixture(autouse=True)
def _isolate_langsmith_tracing_state(request: pytest.FixtureRequest):
    """Prevent LangSmith env vars, caches, and background clients leaking across tests.

    Tests calling ``maybe_enable_langsmith_tracing()`` write ``LANGCHAIN_API_KEY`` and
    ``LANGCHAIN_TRACING_V2`` directly into ``os.environ``, which ``monkeypatch.delenv``
    does not remove on teardown when those variables were initially absent. Similarly,
    ``langsmith.utils.get_env_var`` caches env lookups across tests. If either leaks into
    a later test that invokes real ``langchain_core`` runnables, LangChain constructs a
    cached ``langsmith.Client`` whose background thread attempts outbound HTTPS calls to
    ``api.smith.langchain.com`` and trips ``socket_connect_guard``.
    """
    with _isolate_langsmith_tracing_state_ctx(request):
        yield


@pytest.fixture
def socket_connect_guard(monkeypatch: pytest.MonkeyPatch):
    """Block all socket.connect calls and track attempts.

    Returns a tuple of (attempts_list, blocked_function) so tests can assert
    that the guard was active and no connections were attempted.
    """
    attempts: list[object] = []

    def _blocked_connect(self, address):  # noqa: ANN001
        attempts.append(address)
        raise AssertionError("socket.connect should not be called during this test")

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    return attempts, _blocked_connect


@pytest.fixture(autouse=True)
def _restore_viz_theme_globals():
    """Isolate the shared plotly theme so tests cannot leak palette state.

    ``pa_core.viz.theme`` keeps module-level globals (``TEMPLATE``, the colorway,
    fonts, backgrounds and thresholds) that ``reload_theme``/``reload_thresholds``
    -- and ``dashboard.app.apply_theme`` -- reassign in place. Tests such as
    ``test_apply_theme`` and ``test_theme_reload`` rewrite the colorway to a short
    custom palette and never restore it, which silently leaks into later tests that
    assert on colour assignment (e.g. the risk-return sleeve legend, which expects
    one distinct colour per sleeve). Snapshot the globals before each test and
    restore them afterwards so theme state stays isolated regardless of test order.
    """
    from pa_core.viz import theme

    attrs = ("TEMPLATE", "_COLORWAY", "_FONT", "_PAPER_BG", "_PLOT_BG", "THRESHOLDS")
    saved = {name: getattr(theme, name) for name in attrs if hasattr(theme, name)}
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(theme, name, value)


@pytest.fixture
def fake_langsmith_run(monkeypatch):
    """Exercise the real tracing helper against an offline created-run SDK double."""
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace

    run = SimpleNamespace(
        id="11111111-2222-4333-8444-555555555555",
        url="https://smith.langchain.com/r/11111111-2222-4333-8444-555555555555",
    )
    state = SimpleNamespace(run=run, active=None, calls=[], fail_on=None)

    @contextmanager
    def trace(name, **kwargs):
        from datetime import datetime, timezone

        state.calls.append({"name": name, **kwargs})
        if state.fail_on == "enter":
            raise RuntimeError("synthetic telemetry entry failure")
        project_name = kwargs.get("project_name")
        if project_name:
            run.session_name = project_name
        run.start_time = datetime.now(timezone.utc)
        state.active = run
        try:
            yield run
        finally:
            state.active = None
            if state.fail_on == "exit":
                raise RuntimeError("synthetic telemetry exit failure")

    def get_current_run_tree():
        return state.active

    monkeypatch.setitem(
        sys.modules,
        "langsmith",
        SimpleNamespace(
            run_helpers=SimpleNamespace(
                trace=trace,
                tracing_context=lambda **_kwargs: nullcontext(),
                get_current_run_tree=get_current_run_tree,
            )
        ),
    )
    monkeypatch.setenv("LANGSMITH_API_KEY", "offline-sdk-double")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    return state


_LIVE_LLM_MARKER_TOKEN = re.compile(r"\blive_llm\b")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep ``live_llm`` tests opt-in even when callers override ``addopts``.

    ``pyproject.toml`` sets ``addopts = "-m 'not live_llm'"``, so default pytest
    runs deselect ``live_llm`` tests via marker expressions. Callers that pass
    ``-o addopts=`` (or a ``-m`` expression that does not mention ``live_llm``)
    clear that default; enforce the same deselection here unless ``-m``
    explicitly references ``live_llm``.
    """
    markexpr = (getattr(config.option, "markexpr", "") or "").strip()
    if _LIVE_LLM_MARKER_TOKEN.search(markexpr):
        return
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        if item.get_closest_marker("live_llm") is not None:
            deselected.append(item)
        else:
            kept.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept
