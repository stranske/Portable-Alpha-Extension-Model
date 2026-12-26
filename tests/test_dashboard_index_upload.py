"""Tests for shared dashboard index CSV upload loading (Monthly_TR column contract)."""

from __future__ import annotations

import importlib.util
import io
import os
import runpy
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd
import pytest

from dashboard.utils import load_uploaded_index_returns
from pa_core.config import ModelConfig
from pa_core.data import load_index_returns

_REPRO_CSV_BYTES = b"Date,DivYield,Monthly_TR\n2020-01-01,0.02,0.01\n2020-02-01,0.021,0.005\n"


def _load_stress_lab_module() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "6_Stress_Lab.py"
    spec = importlib.util.spec_from_file_location("stress_lab_upload_test", module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load Stress Lab page module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeColumn:
    def __enter__(self) -> _FakeColumn:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


class _FakeStressStreamlit:
    def __init__(self, *, uploaded_file: Any) -> None:
        self.session_state: dict[str, Any] = {}
        self.sidebar = self
        self.uploaded_file = uploaded_file
        self.errors: list[str] = []

    def title(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def markdown(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def subheader(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def file_uploader(self, *_args: Any, **_kwargs: Any) -> Any:
        return self.uploaded_file

    def checkbox(self, *_args: Any, **_kwargs: Any) -> bool:
        return False

    def number_input(self, *_args: Any, **kwargs: Any) -> Any:
        return kwargs.get("value", 0)

    def slider(self, *_args: Any, **kwargs: Any) -> Any:
        return kwargs.get("value", 0.5)

    def selectbox(self, *_args: Any, **kwargs: Any) -> Any:
        options = kwargs.get("options", ["2008_vol_regime"])
        index = kwargs.get("index", 0)
        return options[index]

    def button(self, *_args: Any, **_kwargs: Any) -> bool:
        return True

    def columns(self, n: int) -> list[_FakeColumn]:
        return [_FakeColumn() for _ in range(n)]

    def dataframe(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def info(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def error(self, message: str) -> None:
        self.errors.append(message)

    def download_button(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _FakeGridStreamlit(ModuleType):
    def __init__(self, *, uploads: dict[str, Any]) -> None:
        super().__init__("streamlit")
        self.session_state: dict[str, Any] = {}
        self.sidebar = self
        self.uploads = uploads
        self.errors: list[str] = []
        self.infos: list[str] = []

    def __enter__(self) -> _FakeGridStreamlit:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def title(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def markdown(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def subheader(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def tabs(self, _labels: list[str]) -> tuple[_FakeGridStreamlit, _FakeGridStreamlit]:
        return self, self

    def file_uploader(self, label: str, **_kwargs: Any) -> Any:
        return self.uploads.get(label)

    def checkbox(self, *_args: Any, **_kwargs: Any) -> bool:
        return False

    def number_input(self, *_args: Any, **kwargs: Any) -> Any:
        return kwargs.get("value", 0)

    def selectbox(self, *_args: Any, **kwargs: Any) -> Any:
        options = kwargs.get("options", [])
        return options[kwargs.get("index", 0)]

    def button(self, label: str, **_kwargs: Any) -> bool:
        return label == "Run sweep"

    def progress(self, *_args: Any, **_kwargs: Any) -> _FakeGridStreamlit:
        return self

    def empty(self) -> None:
        pass

    def plotly_chart(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def page_link(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def warning(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def info(self, message: str) -> None:
        self.infos.append(message)

    def error(self, message: str) -> None:
        self.errors.append(message)

    def success(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def download_button(self, *_args: Any, **_kwargs: Any) -> None:
        pass


class _FakeApp(ModuleType):
    def __init__(self) -> None:
        super().__init__("dashboard.app")

    def apply_theme(self, _path: str) -> None:
        pass

    def render_settings_sidebar(self) -> tuple[None, str]:
        return None, "theme.yaml"


class _FakeFigure:
    def add_scatter(self, **_kwargs: Any) -> None:
        pass

    def update_traces(self, **_kwargs: Any) -> None:
        pass


def _patch_runpy_global(module: dict[str, Any], name: str, value: Any) -> None:
    module[name] = value
    module["main"].__globals__[name] = value


def test_stress_lab_and_grid_prefer_monthly_tr_column(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both Stress Lab and Scenario Grid must load Monthly_TR ([0.01, 0.005]), not DivYield."""
    # 1. Stress Lab helper and main() upload flow
    stress_lab = _load_stress_lab_module()
    assert stress_lab._read_index_csv(io.BytesIO(_REPRO_CSV_BYTES)).tolist() == [0.01, 0.005]

    stress_st = _FakeStressStreamlit(uploaded_file=io.BytesIO(_REPRO_CSV_BYTES))
    stress_seen: list[list[float]] = []

    class _FakeOrchestrator:
        def __init__(self, _config: ModelConfig, index_series: pd.Series) -> None:
            stress_seen.append(index_series.tolist())

        def run(self, *, seed: int) -> tuple[dict[str, Any], pd.DataFrame]:
            return {}, pd.DataFrame({"Agent": ["Base"], "Return": [0.01]})

    monkeypatch.setattr(stress_lab, "st", stress_st)
    monkeypatch.setattr(stress_lab, "render_settings_sidebar", lambda: (None, "theme.yml"))
    monkeypatch.setattr(stress_lab, "apply_theme", lambda _path: None)
    monkeypatch.setattr(stress_lab, "current_scenario_config", lambda _state: None)
    monkeypatch.setattr(stress_lab, "current_index_returns", lambda _state: None)
    monkeypatch.setattr(
        stress_lab,
        "build_sample_model_config",
        lambda **kwargs: ModelConfig.model_validate(
            {
                "Number of simulations": 100,
                "Number of months": 6,
                "financing_mode": "broadcast",
                "Total fund capital (mm)": 100.0,
                "External PA capital (mm)": 30.0,
                "Active Extension capital (mm)": 30.0,
                "Internal PA capital (mm)": 30.0,
                "External PA alpha fraction": 0.5,
                "Active share": 0.5,
            }
        ),
    )
    monkeypatch.setattr(stress_lab, "SimulatorOrchestrator", _FakeOrchestrator)
    monkeypatch.setattr(
        stress_lab, "build_constraint_report", lambda *_args, **_kwargs: pd.DataFrame()
    )
    monkeypatch.setattr(stress_lab, "build_delta_table", lambda *_args: pd.DataFrame())
    monkeypatch.setattr(stress_lab, "format_delta_table", lambda frame: frame)
    monkeypatch.setattr(stress_lab, "build_stress_workbook", lambda *_args: b"xlsx")
    monkeypatch.setattr(stress_lab, "_config_diff", lambda *_args: pd.DataFrame())

    stress_lab.main()

    assert not stress_st.errors
    assert stress_seen == [[0.01, 0.005], [0.01, 0.005]]

    # 2. Scenario Grid helper and main() upload flow
    grid_st = _FakeGridStreamlit(
        uploads={"Index returns CSV (Monthly_TR column)": io.BytesIO(_REPRO_CSV_BYTES)}
    )
    monkeypatch.setitem(sys.modules, "streamlit", grid_st)
    monkeypatch.setitem(sys.modules, "dashboard.app", _FakeApp())
    grid_module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "5_Scenario_Grid.py")
    )

    assert grid_module["_read_index_csv"](io.BytesIO(_REPRO_CSV_BYTES)).tolist() == [0.01, 0.005]

    grid_seen: list[list[float]] = []

    def _fake_sweep(
        _cfg: Any, index_series: pd.Series, _seed: int, progress: Any = None
    ) -> list[Any]:
        grid_seen.append(index_series.tolist())
        return []

    _patch_runpy_global(grid_module, "st", grid_st)
    _patch_runpy_global(grid_module, "render_settings_sidebar", lambda: (None, "theme.yml"))
    _patch_runpy_global(grid_module, "apply_theme", lambda _path: None)
    _patch_runpy_global(
        grid_module,
        "build_sample_model_config",
        lambda **_kwargs: type("Cfg", (), {"total_fund_capital": 100.0})(),
    )
    _patch_runpy_global(grid_module, "make_grid_cache_key", lambda *_args: "grid-key")
    _patch_runpy_global(grid_module, "run_parameter_sweep_cached", _fake_sweep)
    _patch_runpy_global(
        grid_module,
        "sweep_results_to_dataframe",
        lambda _results: pd.DataFrame(
            {
                "Agent": ["Total"],
                "active_share": [0.5],
                "theta_extpa": [0.5],
                "terminal_AnnReturn": [0.08],
                "monthly_AnnVol": [0.04],
            }
        ),
    )
    _patch_runpy_global(
        grid_module, "grid_heatmap", type("Heatmap", (), {"make": lambda *_a, **_k: _FakeFigure()})
    )
    _patch_runpy_global(grid_module, "render_png_download", lambda *_a, **_k: None)

    grid_module["main"]()

    assert not grid_st.errors
    assert grid_seen == [[0.01, 0.005]]


def test_wizard_and_shared_helper_prefer_monthly_tr_column() -> None:
    """Wizard and shared helper must match Stress Lab and Scenario Grid on Monthly_TR."""
    assert load_uploaded_index_returns(_REPRO_CSV_BYTES).tolist() == [0.01, 0.005]
    assert load_uploaded_index_returns(io.BytesIO(_REPRO_CSV_BYTES)).tolist() == [0.01, 0.005]

    class _ReadOnlyBinary:
        def read(self) -> bytes:
            return _REPRO_CSV_BYTES

    class _ReadOnlyText:
        def read(self) -> str:
            return _REPRO_CSV_BYTES.decode("utf-8")

    assert load_uploaded_index_returns(_ReadOnlyBinary()).tolist() == [0.01, 0.005]
    assert load_uploaded_index_returns(_ReadOnlyText()).tolist() == [0.01, 0.005]

    with pytest.raises(TypeError, match="Expected uploaded CSV bytes"):
        load_uploaded_index_returns(12345)

    unsorted_bytes = (
        b"Date,DivYield,Monthly_TR\n"
        b"2020-03-01,0.022,0.03\n"
        b"2020-01-01,0.02,0.01\n"
        b"2020-02-01,0.021,0.02\n"
    )
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / "unsorted.csv"
        tmp_path.write_bytes(unsorted_bytes)
        expected = load_index_returns(tmp_path)
    assert isinstance(expected.index, pd.DatetimeIndex)
    assert expected.index.is_monotonic_increasing
    assert expected.tolist() == [0.01, 0.02, 0.03]
    for uploaded in (
        unsorted_bytes,
        bytearray(unsorted_bytes),
        memoryview(unsorted_bytes),
        io.StringIO(unsorted_bytes.decode("utf-8")),
    ):
        actual = load_uploaded_index_returns(uploaded)
        assert isinstance(actual.index, pd.DatetimeIndex)
        pd.testing.assert_series_equal(actual, expected)

    wizard_module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "3_Scenario_Wizard.py")
    )
    assert wizard_module["_read_index_csv_bytes"](_REPRO_CSV_BYTES).tolist() == [0.01, 0.005]


def test_scenario_grid_errors_when_uploaded_csv_missing_monthly_tr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario Grid should surface a Monthly_TR column error instead of picking first numeric."""
    bad_csv = b"Date,DivYield\n2020-01-01,0.02\n2020-02-01,0.021\n"
    grid_st = _FakeGridStreamlit(
        uploads={"Index returns CSV (Monthly_TR column)": io.BytesIO(bad_csv)}
    )
    monkeypatch.setitem(sys.modules, "streamlit", grid_st)
    monkeypatch.setitem(sys.modules, "dashboard.app", _FakeApp())
    grid_module = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "dashboard" / "pages" / "5_Scenario_Grid.py")
    )
    _patch_runpy_global(grid_module, "st", grid_st)
    _patch_runpy_global(grid_module, "render_settings_sidebar", lambda: (None, "theme.yml"))
    _patch_runpy_global(grid_module, "apply_theme", lambda _path: None)

    grid_module["main"]()

    assert any("Monthly_TR" in msg for msg in grid_st.errors)


def test_load_uploaded_index_returns_leaves_no_temp_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Temporary files created during upload parsing must be removed on success and error."""
    with tempfile.TemporaryDirectory() as isolated_tmp:
        monkeypatch.setattr(tempfile, "tempdir", isolated_tmp)

        series = load_uploaded_index_returns(_REPRO_CSV_BYTES)
        assert series.tolist() == [0.01, 0.005]
        assert os.listdir(isolated_tmp) == []

        with pytest.raises(ValueError, match="Monthly_TR"):
            load_uploaded_index_returns(b"Date,DivYield\n2020-01-01,0.02\n")
        assert os.listdir(isolated_tmp) == []
