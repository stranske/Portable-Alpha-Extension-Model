"""Dashboard index CSV uploads should follow core Monthly_TR column selection."""

from __future__ import annotations

import io
import runpy
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

REPRODUCTION_INDEX_CSV_BYTES = (
    b"Date,Return,Monthly_TR\n2026-01-31,0.99,0.01\n2026-02-28,0.88,0.005\n"
)

MISSING_MONTHLY_TR_CSV_BYTES = b"Date,Return\n2026-01-31,0.01\n2026-02-28,0.005\n"

EXPECTED_MONTHLY_TR_RETURNS = [0.01, 0.005]


def test_utils_load_index_returns_from_bytes_prefers_monthly_tr() -> None:
    """Shared dashboard helper must use core Monthly_TR selection, not first numeric column."""
    from dashboard.utils import load_index_returns_from_bytes

    assert (
        load_index_returns_from_bytes(REPRODUCTION_INDEX_CSV_BYTES).tolist()
        == EXPECTED_MONTHLY_TR_RETURNS
    )


def test_stress_lab_and_grid_prefer_monthly_tr_column() -> None:
    """Stress Lab and Scenario Grid must not take the first numeric Return column."""
    upload = io.BytesIO(REPRODUCTION_INDEX_CSV_BYTES)
    expected = EXPECTED_MONTHLY_TR_RETURNS

    stress_lab = runpy.run_path("dashboard/pages/6_Stress_Lab.py")
    assert (
        stress_lab["load_index_returns_from_upload"](
            io.BytesIO(REPRODUCTION_INDEX_CSV_BYTES)
        ).tolist()
        == expected
    )

    grid = runpy.run_path("dashboard/pages/5_Scenario_Grid.py")
    assert grid["load_index_returns_from_upload"](upload).tolist() == expected


def test_load_index_returns_from_upload_closes_temp_handle_before_loading(monkeypatch) -> None:
    """The temp CSV handle must be closed before reopening by name (Windows) and cleaned up."""
    import dashboard.utils as dashboard_utils

    real_factory = tempfile.NamedTemporaryFile
    created: list[Any] = []

    def _spy_factory(*args: Any, **kwargs: Any) -> Any:
        tmp = real_factory(*args, **kwargs)
        created.append(tmp)
        return tmp

    seen: dict[str, Any] = {}

    def _fake_loader(path: str) -> pd.Series:
        seen["path"] = path
        seen["handle_closed"] = created[0].closed
        seen["payload"] = Path(path).read_bytes()
        return pd.Series(EXPECTED_MONTHLY_TR_RETURNS)

    monkeypatch.setattr(dashboard_utils.tempfile, "NamedTemporaryFile", _spy_factory)
    monkeypatch.setattr(dashboard_utils, "load_index_returns", _fake_loader)

    result = dashboard_utils.load_index_returns_from_upload(
        io.BytesIO(REPRODUCTION_INDEX_CSV_BYTES)
    )

    assert result.tolist() == EXPECTED_MONTHLY_TR_RETURNS
    assert seen["handle_closed"] is True
    assert seen["payload"] == REPRODUCTION_INDEX_CSV_BYTES
    assert not Path(seen["path"]).exists()


def test_load_index_returns_from_upload_cleans_up_temp_file_on_error() -> None:
    """A rejected CSV must still remove the temporary file."""
    import dashboard.utils as dashboard_utils

    paths: list[str] = []
    real_loader = dashboard_utils.load_index_returns

    def _recording_loader(path: str) -> pd.Series:
        paths.append(path)
        return real_loader(path)

    original = dashboard_utils.load_index_returns
    dashboard_utils.load_index_returns = _recording_loader
    try:
        with pytest.raises(ValueError, match="Monthly_TR"):
            dashboard_utils.load_index_returns_from_upload(io.BytesIO(MISSING_MONTHLY_TR_CSV_BYTES))
    finally:
        dashboard_utils.load_index_returns = original

    assert len(paths) == 1
    assert not Path(paths[0]).exists()


class _GridUpload:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def getvalue(self) -> bytes:
        return self.payload


class _GridFakeStreamlit(ModuleType):
    """Minimal ``st`` stand-in that drives the Scenario Grid compute tab with an upload."""

    def __init__(self, upload: _GridUpload) -> None:
        super().__init__("streamlit")
        self.session_state: dict = {}
        self.errors: list[str] = []
        self.upload = upload
        self.sidebar = self

    def __enter__(self) -> _GridFakeStreamlit:
        return self

    def __exit__(self, *_exc: Any) -> bool:
        return False

    def error(self, message: str) -> None:
        self.errors.append(message)

    def tabs(self, _labels: list[str]) -> tuple[_GridFakeStreamlit, _GridFakeStreamlit]:
        return self, self

    def file_uploader(self, label: str, **_kwargs: Any) -> Any:
        return self.upload if label.startswith("Index returns CSV") else None

    def checkbox(self, _label: str, **_kwargs: Any) -> bool:
        return False

    def number_input(self, _label: str, **kwargs: Any) -> Any:
        return kwargs["value"]

    def selectbox(self, _label: str, options: list[Any], **kwargs: Any) -> Any:
        return options[kwargs.get("index", 0)]

    def button(self, _label: str, **_kwargs: Any) -> bool:
        return False

    def __getattr__(self, _name: str) -> Any:
        return lambda *_args, **_kwargs: None


def test_scenario_grid_preserves_csv_upload_error_message(monkeypatch) -> None:
    """CSV diagnostics must reach the user verbatim, not via friendly_validation_error_message."""
    fake_app = ModuleType("dashboard.app")
    fake_app.apply_theme = lambda _path: None  # type: ignore[attr-defined]
    fake_app.render_settings_sidebar = lambda: (None, "theme.yaml")  # type: ignore[attr-defined]
    fake_st = _GridFakeStreamlit(_GridUpload(MISSING_MONTHLY_TR_CSV_BYTES))
    monkeypatch.setitem(sys.modules, "streamlit", fake_st)
    monkeypatch.setitem(sys.modules, "dashboard.app", fake_app)

    grid = runpy.run_path("dashboard/pages/5_Scenario_Grid.py")
    grid["main"]()

    assert len(fake_st.errors) == 1
    message = fake_st.errors[0]
    assert message.startswith("Invalid index returns CSV: ")
    assert "Monthly_TR" in message
    assert "Available columns: [Date, Return]" in message
