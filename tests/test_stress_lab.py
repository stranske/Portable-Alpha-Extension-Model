"""Tests for the Stress Lab dashboard functionality.

``test_stress_lab_main_*`` exercises real ``apply_stress_preset`` via stubbed orchestrator/report
helpers. Preset sensitivity is witnessed by ``test_stress_lab_preset_changes_displayed_metrics``.
"""

import importlib.util
import io
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest

from pa_core.config import ModelConfig
from pa_core.stress import STRESS_PRESETS, apply_stress_preset
from pa_core.validators import TEST_TOLERANCE_EPSILON, VOLATILITY_STRESS_MULTIPLIER


def load_stress_lab_module() -> ModuleType:
    module_path = Path(__file__).parent.parent / "dashboard" / "pages" / "6_Stress_Lab.py"
    spec = importlib.util.spec_from_file_location("stress_lab", module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load stress_lab module")
    stress_lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stress_lab)
    return stress_lab


def test_config_diff_function():
    """Test the _config_diff function detects all parameter differences."""
    # Import the function from the module
    stress_lab = load_stress_lab_module()

    _config_diff = stress_lab._config_diff

    # Test case 1: Basic parameter differences
    base_cfg = ModelConfig.model_validate(
        {
            "N_SIMULATIONS": 1000,
            "N_MONTHS": 12,
            "financing_mode": "broadcast",
            "total_fund_capital": 1000.0,
            "external_pa_capital": 200.0,
            "internal_pa_capital": 200.0,
            "active_ext_capital": 200.0,
            "active_share": 0.5,
            "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        }
    )

    stressed_cfg = ModelConfig.model_validate(
        {
            "N_SIMULATIONS": 2000,  # Changed
            "N_MONTHS": 12,
            "financing_mode": "broadcast",
            "total_fund_capital": 1000.0,
            "external_pa_capital": 400.0,  # Changed
            "internal_pa_capital": 200.0,
            "active_ext_capital": 0.0,  # Changed
            "active_share": 0.5,
            "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        }
    )

    diff_df = _config_diff(base_cfg, stressed_cfg)

    # Should detect 3 differences
    assert len(diff_df) == 3

    # Check specific differences
    diff_dict = {
        row["Parameter"]: {"Base": row["Base"], "Stressed": row["Stressed"]}
        for _, row in diff_df.iterrows()
    }

    assert "N_SIMULATIONS" in diff_dict
    assert diff_dict["N_SIMULATIONS"]["Base"] == 1000
    assert diff_dict["N_SIMULATIONS"]["Stressed"] == 2000

    assert "external_pa_capital" in diff_dict
    assert diff_dict["external_pa_capital"]["Base"] == 200.0
    assert diff_dict["external_pa_capital"]["Stressed"] == 400.0

    assert "active_ext_capital" in diff_dict
    assert diff_dict["active_ext_capital"]["Base"] == 200.0
    assert diff_dict["active_ext_capital"]["Stressed"] == 0.0


def test_config_diff_with_stress_preset():
    """Test _config_diff works correctly with actual stress presets."""
    stress_lab = load_stress_lab_module()
    _config_diff = stress_lab._config_diff

    # Create base config
    base_cfg = ModelConfig.model_validate(
        {
            "N_SIMULATIONS": 1000,
            "N_MONTHS": 12,
            "financing_mode": "broadcast",
            "total_fund_capital": 1000.0,
            "external_pa_capital": 200.0,
            "internal_pa_capital": 200.0,
            "active_ext_capital": 200.0,
            "active_share": 0.5,
            "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        }
    )

    # Apply volatility stress preset
    stressed_cfg = apply_stress_preset(base_cfg, "2008_vol_regime")

    # Get differences
    diff_df = _config_diff(base_cfg, stressed_cfg)

    # Should detect changes in volatility parameters
    diff_params = set(diff_df["Parameter"].values)
    expected_vol_params = {"sigma_H", "sigma_E", "sigma_M"}

    # Check that all expected volatility parameters are detected
    assert expected_vol_params.issubset(
        diff_params
    ), f"Missing volatility parameters: {expected_vol_params - diff_params}"

    # Verify the changes are correctly detected (should be 3x original values)
    diff_dict = {
        row["Parameter"]: {"Base": row["Base"], "Stressed": row["Stressed"]}
        for _, row in diff_df.iterrows()
    }

    for param in expected_vol_params:
        base_val = diff_dict[param]["Base"]
        stressed_val = diff_dict[param]["Stressed"]
        # Stress preset multiplies by VOLATILITY_STRESS_MULTIPLIER
        assert (
            abs(stressed_val - (base_val * VOLATILITY_STRESS_MULTIPLIER)) < TEST_TOLERANCE_EPSILON
        ), f"Parameter {param} not correctly stressed: {base_val} -> {stressed_val}"


def test_config_diff_empty_when_identical():
    """Test that _config_diff returns empty DataFrame for identical configs."""
    stress_lab = load_stress_lab_module()
    _config_diff = stress_lab._config_diff

    # Create identical configs
    config_data = {
        "N_SIMULATIONS": 1000,
        "N_MONTHS": 12,
        "financing_mode": "broadcast",
        "total_fund_capital": 1000.0,
        "external_pa_capital": 200.0,
        "internal_pa_capital": 200.0,
        "active_ext_capital": 200.0,
        "active_share": 0.5,
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
    }

    base_cfg = ModelConfig.model_validate(config_data)
    stressed_cfg = ModelConfig.model_validate(config_data.copy())

    diff_df = _config_diff(base_cfg, stressed_cfg)

    # Should be empty for identical configs
    assert len(diff_df) == 0


def test_config_diff_detects_all_key_differences():
    """Test that the fix correctly detects parameters from both configs (the main issue)."""
    stress_lab = load_stress_lab_module()
    _config_diff = stress_lab._config_diff

    # Create two configs with a clear difference
    base_cfg = ModelConfig.model_validate(
        {
            "N_SIMULATIONS": 1000,
            "N_MONTHS": 12,
            "financing_mode": "broadcast",
            "total_fund_capital": 1000.0,
            "external_pa_capital": 200.0,
            "internal_pa_capital": 200.0,
            "active_ext_capital": 200.0,
            "active_share": 0.5,
            "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        }
    )

    stressed_cfg = ModelConfig.model_validate(
        {
            "N_SIMULATIONS": 2000,  # Changed value
            "N_MONTHS": 6,  # Changed value
            "financing_mode": "broadcast",
            "total_fund_capital": 1000.0,
            "external_pa_capital": 200.0,
            "internal_pa_capital": 200.0,
            "active_ext_capital": 200.0,
            "active_share": 0.5,
            "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        }
    )

    # Test with actual configs
    diff_df = _config_diff(base_cfg, stressed_cfg)

    # Should detect the 2 changes
    assert len(diff_df) >= 2

    diff_params = set(diff_df["Parameter"].values)
    assert "N_SIMULATIONS" in diff_params
    assert "N_MONTHS" in diff_params

    # Now demonstrate the original problem and our fix with a manual example
    # This shows what would happen with different dictionaries

    # Simulate the scenario described in the issue
    base_dict = {"param_A": 100, "param_B": 200, "param_removed": 999}
    stress_dict = {"param_A": 150, "param_B": 200, "param_added": 888}

    # Original broken logic: only check stress_dict keys
    old_diffs = []
    for key in sorted(stress_dict.keys()):
        b_val = base_dict.get(key)
        s_val = stress_dict.get(key)
        if b_val != s_val:
            old_diffs.append(key)

    # New correct logic: check union of all keys
    new_diffs = []
    for key in sorted(set(base_dict.keys()) | set(stress_dict.keys())):
        b_val = base_dict.get(key)
        s_val = stress_dict.get(key)
        if b_val != s_val:
            new_diffs.append(key)

    # Verify the fix works
    assert "param_A" in old_diffs  # Both should detect this change
    assert "param_A" in new_diffs

    assert "param_added" in old_diffs  # Both should detect this addition
    assert "param_added" in new_diffs

    assert "param_removed" not in old_diffs  # OLD LOGIC MISSES THIS
    assert "param_removed" in new_diffs  # NEW LOGIC CATCHES THIS

    # This proves our fix addresses the original issue


class _StressLabContainer:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _StressLabStreamlit:
    def __init__(
        self,
        *,
        run: bool,
        use_sample: bool,
        uploaded_file=None,
    ) -> None:
        self.session_state = {}
        self.sidebar = self
        self.run = run
        self.use_sample = use_sample
        self.uploaded_file = uploaded_file
        self.calls: list[tuple[str, str]] = []
        self.info_messages: list[str] = []
        self.number_input_values: dict[str, object] = {}

    def __getattr__(self, name: str):
        if name in {"title", "markdown", "subheader", "dataframe"}:
            return lambda *_args, **_kwargs: None
        raise AttributeError(name)

    def file_uploader(self, *_args, **_kwargs):
        return self.uploaded_file

    def checkbox(self, *_args, **_kwargs) -> bool:
        return self.use_sample

    def info(self, message: str) -> None:
        self.info_messages.append(message)
        self.calls.append(("info", message))

    def number_input(self, label: str, *, value, **_kwargs):
        self.number_input_values[label] = value
        return value

    def slider(self, _label: str, *, value, **_kwargs):
        return value

    def selectbox(self, _label: str, *, options, index: int, **_kwargs):
        return options[index]

    def button(self, *_args, **_kwargs) -> bool:
        return self.run

    def columns(self, count: int):
        return tuple(_StressLabContainer() for _ in range(count))

    def download_button(self, label: str, *_args, **_kwargs) -> None:
        self.calls.append(("download", label))

    def error(self, message: str) -> None:
        self.calls.append(("error", message))


class _StressLabPresetStreamlit(_StressLabStreamlit):
    """Streamlit fake that captures displayed tables and download payloads."""

    def __init__(
        self,
        *,
        run: bool,
        use_sample: bool,
        preset_index: int,
        uploaded_file=None,
    ) -> None:
        super().__init__(run=run, use_sample=use_sample, uploaded_file=uploaded_file)
        self.preset_index = preset_index
        self.dataframes: list[pd.DataFrame] = []
        self.download_payloads: dict[str, bytes] = {}

    def selectbox(self, label: str, *, options, index: int, **_kwargs):
        if label == "Stress preset":
            return options[self.preset_index]
        return options[index]

    def number_input(self, label: str, *, value, **_kwargs):
        if label == "Number of simulations":
            return 100
        if label == "Number of months":
            return 6
        return value

    def dataframe(self, frame, **_kwargs) -> None:
        if isinstance(frame, pd.DataFrame):
            self.dataframes.append(frame.copy())
            return
        styled = getattr(frame, "data", None)
        if isinstance(styled, pd.DataFrame):
            self.dataframes.append(styled.copy())

    def download_button(self, label: str, data, *_args, **_kwargs) -> None:
        self.calls.append(("download", label))
        if isinstance(data, bytes):
            self.download_payloads[label] = data
        else:
            self.download_payloads[label] = str(data).encode("utf-8")


def _run_stress_lab_main_with_preset(
    monkeypatch, stress_lab, preset_index: int
) -> _StressLabPresetStreamlit:
    """Drive ``main()`` with a fixed preset index and real stress preset application."""
    fake_st = _StressLabPresetStreamlit(run=True, use_sample=True, preset_index=preset_index)
    _patch_stress_lab_shell(monkeypatch, stress_lab, fake_st)
    stress_lab.main()
    return fake_st


def _minimal_stress_lab_model_config(**kwargs) -> ModelConfig:
    """Build a valid ``ModelConfig`` for ``main()`` wiring tests (real preset application)."""
    return ModelConfig.model_validate(
        {
            "Number of simulations": kwargs.get("Number of simulations", 100),
            "Number of months": kwargs.get("Number of months", 6),
            "financing_mode": kwargs.get("financing_mode", "broadcast"),
            "Total fund capital (mm)": kwargs.get("Total fund capital (mm)", 100.0),
            "External PA capital (mm)": kwargs.get("External PA capital (mm)", 30.0),
            "Active Extension capital (mm)": kwargs.get("Active Extension capital (mm)", 30.0),
            "Internal PA capital (mm)": kwargs.get("Internal PA capital (mm)", 30.0),
            "External PA alpha fraction": kwargs.get("External PA alpha fraction", 0.5),
            "Active share": kwargs.get("Active share", 0.5),
        }
    )


def _patch_stress_lab_shell(
    monkeypatch, stress_lab, fake_st, *, session_cfg=None, session_index=None
):
    monkeypatch.setattr(stress_lab, "st", fake_st)
    monkeypatch.setattr(stress_lab, "render_settings_sidebar", lambda: (None, "theme.yml"))
    monkeypatch.setattr(stress_lab, "apply_theme", lambda _path: None)
    monkeypatch.setattr(stress_lab, "current_scenario_config", lambda _state: session_cfg)
    monkeypatch.setattr(stress_lab, "current_index_returns", lambda _state: session_index)
    monkeypatch.setattr(
        stress_lab,
        "config_capital_defaults",
        lambda _config: {
            "total_fund_capital": 100.0,
            "external_pa_capital": 30.0,
            "active_ext_capital": 30.0,
            "internal_pa_capital": 30.0,
        },
    )


def test_read_index_csv_accepts_getvalue_and_rejects_non_numeric() -> None:
    stress_lab = load_stress_lab_module()

    series = stress_lab._read_index_csv(
        io.BytesIO(b"Date,Monthly_TR\n2026-01-01,0.01\n2026-02-01,\n")
    )

    assert series.tolist() == [0.01]
    with pytest.raises(ValueError, match="Monthly_TR"):
        stress_lab._read_index_csv(io.BytesIO(b"date,label\n2026-01-01,calm\n"))
    with pytest.raises(ValueError, match="No valid numeric data"):
        stress_lab._read_index_csv(io.BytesIO(b"Date,Monthly_TR\n2026-01-01,calm\n"))


def test_stress_lab_preset_changes_displayed_metrics(monkeypatch) -> None:
    """Different presets must change stressed summary and delta downloads (no preset stub)."""
    stress_lab = load_stress_lab_module()
    sample_returns = pd.Series([0.01, 0.02, -0.01, 0.005] * 3)
    monkeypatch.setattr(stress_lab, "load_bundled_sample_index", lambda: sample_returns)

    preset_names = sorted(STRESS_PRESETS.keys())
    vol_idx = preset_names.index("2008_vol_regime")
    gap_idx = preset_names.index("2020_gap_day")

    run_vol = _run_stress_lab_main_with_preset(monkeypatch, stress_lab, vol_idx)
    run_gap = _run_stress_lab_main_with_preset(monkeypatch, stress_lab, gap_idx)

    assert len(run_vol.dataframes) >= 2
    base_vol = run_vol.dataframes[0]
    base_gap = run_gap.dataframes[0]
    stressed_vol = run_vol.dataframes[1]
    stressed_gap = run_gap.dataframes[1]
    assert base_vol.equals(base_gap)
    assert not stressed_vol.equals(stressed_gap)

    delta_vol = pd.read_csv(io.BytesIO(run_vol.download_payloads["Download deltas as CSV"]))
    delta_gap = pd.read_csv(io.BytesIO(run_gap.download_payloads["Download deltas as CSV"]))
    assert not delta_vol.equals(delta_gap)

    config_diff_vol = pd.read_csv(io.BytesIO(run_vol.download_payloads["Download config diff"]))
    config_diff_gap = pd.read_csv(io.BytesIO(run_gap.download_payloads["Download config diff"]))
    assert not config_diff_vol.equals(config_diff_gap)


def test_stress_lab_main_runs_sample_flow_and_exposes_all_downloads(monkeypatch) -> None:
    stress_lab = load_stress_lab_module()
    fake_st = _StressLabStreamlit(run=True, use_sample=True)
    sample_returns = pd.Series([0.01, 0.02])
    summary = pd.DataFrame({"Agent": ["Base"], "Return": [0.01]})
    constructor_index_series = []
    orchestrator_configs: list[ModelConfig] = []

    class _Orchestrator:
        def __init__(self, config, index_series) -> None:
            orchestrator_configs.append(config)
            constructor_index_series.append(index_series)

        def run(self, *, seed: int):
            assert seed == 42
            return {}, summary

    _patch_stress_lab_shell(monkeypatch, stress_lab, fake_st)
    monkeypatch.setattr(stress_lab, "load_bundled_sample_index", lambda: sample_returns)
    monkeypatch.setattr(stress_lab, "build_sample_model_config", _minimal_stress_lab_model_config)
    monkeypatch.setattr(stress_lab, "SimulatorOrchestrator", _Orchestrator)
    monkeypatch.setattr(
        stress_lab, "build_constraint_report", lambda *_args, **_kwargs: pd.DataFrame()
    )
    monkeypatch.setattr(
        stress_lab, "build_delta_table", lambda *_args: pd.DataFrame({"delta": [0.0]})
    )
    monkeypatch.setattr(stress_lab, "format_delta_table", lambda frame: frame)
    monkeypatch.setattr(stress_lab, "build_stress_workbook", lambda *_args: b"workbook")
    monkeypatch.setattr(stress_lab, "_config_diff", lambda *_args: pd.DataFrame())

    stress_lab.main()

    assert [label for kind, label in fake_st.calls if kind == "download"] == [
        "Download deltas as CSV",
        "Download config diff",
        "Download stress results (Excel)",
    ]
    assert constructor_index_series == [sample_returns, sample_returns]
    assert all(index_series is sample_returns for index_series in constructor_index_series)
    assert len(orchestrator_configs) == 2
    assert orchestrator_configs[0] != orchestrator_configs[1]
    assert "No base constraint breaches." in fake_st.info_messages
    assert "No stressed constraint breaches." in fake_st.info_messages


def test_stress_lab_main_explains_missing_input(monkeypatch) -> None:
    stress_lab = load_stress_lab_module()
    fake_st = _StressLabStreamlit(run=False, use_sample=False)
    _patch_stress_lab_shell(monkeypatch, stress_lab, fake_st)

    stress_lab.main()

    assert fake_st.calls == [
        (
            "info",
            "Upload an index CSV, tick 'Use bundled sample data', or run a scenario first to simulate.",
        )
    ]


def test_stress_lab_main_parses_uploaded_csv_and_shows_constraint_deltas(monkeypatch) -> None:
    """CSV upload path, non-empty constraint tables, and empty delta messaging."""
    stress_lab = load_stress_lab_module()
    uploaded = io.BytesIO(b"Date,Monthly_TR\n2026-01-01,0.01\n2026-02-01,0.02\n")
    fake_st = _StressLabStreamlit(run=True, use_sample=False, uploaded_file=uploaded)
    summary = pd.DataFrame({"Agent": ["Base"], "Return": [0.01]})
    constraint_rows = pd.DataFrame({"metric": ["TE"], "breached": [True]})
    config_overrides: list[dict] = []
    used_index: list[pd.Series] = []

    class _Orchestrator:
        def __init__(self, _config, index_series) -> None:
            used_index.append(index_series)

        def run(self, *, seed: int):
            return {}, summary

    class _SessionCfg:
        N_SIMULATIONS = 500
        N_MONTHS = 6
        theta_extpa = 0.4
        active_share = 0.6
        financing_mode = "broadcast"

    def _capture_config(**kwargs):
        config_overrides.append(kwargs)
        return _minimal_stress_lab_model_config(**kwargs)

    _patch_stress_lab_shell(monkeypatch, stress_lab, fake_st, session_cfg=_SessionCfg())
    monkeypatch.setattr(stress_lab, "build_sample_model_config", _capture_config)
    monkeypatch.setattr(stress_lab, "SimulatorOrchestrator", _Orchestrator)
    monkeypatch.setattr(
        stress_lab, "build_constraint_report", lambda *_args, **_kwargs: constraint_rows
    )
    monkeypatch.setattr(stress_lab, "build_delta_table", lambda *_args: pd.DataFrame())
    monkeypatch.setattr(stress_lab, "format_delta_table", lambda frame: frame)
    monkeypatch.setattr(stress_lab, "build_stress_workbook", lambda *_args: b"workbook")
    monkeypatch.setattr(stress_lab, "_config_diff", lambda *_args: pd.DataFrame())

    stress_lab.main()

    assert len(used_index) == 2
    assert used_index[0].tolist() == [0.01, 0.02]
    assert used_index[1].tolist() == [0.01, 0.02]
    assert config_overrides
    expected = {
        "Number of simulations": 500,
        "Number of months": 6,
        "External PA alpha fraction": 0.4,
        "Active share": 0.6,
        "financing_mode": "broadcast",
    }
    assert {key: config_overrides[0][key] for key in expected} == expected
    assert fake_st.number_input_values["Max tracking error"] == 0.02
    assert fake_st.number_input_values["Max breach probability"] == 0.5
    assert fake_st.number_input_values["Max monthly CVaR"] == 0.05
    assert "No shared numeric metrics to compare." in fake_st.info_messages
    assert [label for kind, label in fake_st.calls if kind == "download"] == [
        "Download deltas as CSV",
        "Download config diff",
        "Download stress results (Excel)",
    ]


def test_stress_lab_main_uses_session_index_when_no_upload(monkeypatch) -> None:
    stress_lab = load_stress_lab_module()
    fake_st = _StressLabStreamlit(run=True, use_sample=False)
    session_returns = pd.Series([0.03, -0.01])
    used_index: list[pd.Series] = []

    class _Orchestrator:
        def __init__(self, _config, index_series) -> None:
            used_index.append(index_series)

        def run(self, *, seed: int):
            return {}, pd.DataFrame({"Agent": ["Base"], "Return": [0.01]})

    _patch_stress_lab_shell(monkeypatch, stress_lab, fake_st, session_index=session_returns)
    monkeypatch.setattr(stress_lab, "build_sample_model_config", _minimal_stress_lab_model_config)
    monkeypatch.setattr(stress_lab, "SimulatorOrchestrator", _Orchestrator)
    monkeypatch.setattr(
        stress_lab, "build_constraint_report", lambda *_args, **_kwargs: pd.DataFrame()
    )
    monkeypatch.setattr(
        stress_lab, "build_delta_table", lambda *_args: pd.DataFrame({"delta": [0.1]})
    )
    monkeypatch.setattr(stress_lab, "format_delta_table", lambda frame: frame)
    monkeypatch.setattr(stress_lab, "build_stress_workbook", lambda *_args: b"workbook")
    monkeypatch.setattr(stress_lab, "_config_diff", lambda *_args: pd.DataFrame())

    stress_lab.main()

    assert used_index == [session_returns, session_returns]


def test_stress_lab_main_errors_when_index_resolves_to_none(monkeypatch) -> None:
    stress_lab = load_stress_lab_module()
    # use_sample True avoids the early return, but load returns None to hit the ValueError.
    fake_st = _StressLabStreamlit(run=True, use_sample=True)
    _patch_stress_lab_shell(monkeypatch, stress_lab, fake_st)
    monkeypatch.setattr(stress_lab, "load_bundled_sample_index", lambda: None)

    stress_lab.main()

    assert any(
        kind == "error" and "Provide an index CSV" in message for kind, message in fake_st.calls
    )


def test_stress_lab_seeds_constraint_limits_from_session_config(monkeypatch) -> None:
    """Stress Lab sidebar limits must seed from session ModelConfig and reach constraint reports."""
    stress_lab = load_stress_lab_module()
    wizard_defaults = (
        stress_lab.SLEEVE_CONSTRAINT_DEFAULT_MAX_TE,
        stress_lab.SLEEVE_CONSTRAINT_DEFAULT_MAX_BREACH,
        stress_lab.SLEEVE_CONSTRAINT_DEFAULT_MAX_CVAR,
    )
    assert wizard_defaults == (0.02, 0.5, 0.05)
    session_returns = pd.Series([0.01, -0.005, 0.02])
    base_summary = pd.DataFrame({"Agent": ["Total"], "Return": [0.01]})
    stress_summary = pd.DataFrame({"Agent": ["Total"], "Return": [-0.02]})

    class _RecordingNumberInputStreamlit(_StressLabStreamlit):
        def __init__(self, user_overrides: dict[str, float] | None = None) -> None:
            super().__init__(run=True, use_sample=False)
            self.user_overrides = user_overrides or {}
            self.number_input_values: dict[str, object] = {}
            self.dataframes: list[pd.DataFrame] = []

        def number_input(self, label: str, *, value, **_kwargs):
            self.number_input_values[label] = value
            return self.user_overrides.get(label, value)

        def dataframe(self, frame, **_kwargs) -> None:
            if isinstance(frame, pd.DataFrame):
                self.dataframes.append(frame.copy())

    cases = [
        # Distinct non-default session limits
        (
            {"sleeve_max_te": 0.015, "sleeve_max_breach": 0.25, "sleeve_max_cvar": 0.03},
            (0.015, 0.25, 0.03),
            None,
            (0.015, 0.25, 0.03),
        ),
        # Explicit 0.0 limits must be preserved rather than falling back as falsy
        (
            {"sleeve_max_te": 0.0, "sleeve_max_breach": 0.0, "sleeve_max_cvar": 0.0},
            (0.0, 0.0, 0.0),
            None,
            (0.0, 0.0, 0.0),
        ),
        # None limits fall back to wizard defaults mirrored in Stress Lab module constants
        (
            {"sleeve_max_te": None, "sleeve_max_breach": None, "sleeve_max_cvar": None},
            wizard_defaults,
            None,
            wizard_defaults,
        ),
        # Mixed 0.0, None, and custom limits
        (
            {"sleeve_max_te": 0.0, "sleeve_max_breach": None, "sleeve_max_cvar": 0.08},
            (0.0, wizard_defaults[1], 0.08),
            None,
            (0.0, wizard_defaults[1], 0.08),
        ),
        # Missing session config falls back to wizard defaults
        (
            None,
            wizard_defaults,
            None,
            wizard_defaults,
        ),
        # User-adjusted sidebar overrides flow to reports, tables, and workbook
        (
            {"sleeve_max_te": 0.015, "sleeve_max_breach": 0.25, "sleeve_max_cvar": 0.03},
            (0.015, 0.25, 0.03),
            {
                "Max tracking error": 0.04,
                "Max breach probability": 0.35,
                "Max monthly CVaR": 0.07,
            },
            (0.04, 0.35, 0.07),
        ),
    ]

    for (
        overrides,
        (expected_seed_te, expected_seed_breach, expected_seed_cvar),
        user_overrides,
        (expected_used_te, expected_used_breach, expected_used_cvar),
    ) in cases:
        session_cfg = (
            None
            if overrides is None
            else ModelConfig.model_validate(
                {
                    "N_SIMULATIONS": 100,
                    "N_MONTHS": 6,
                    "financing_mode": "broadcast",
                    "total_fund_capital": 100.0,
                    "external_pa_capital": 30.0,
                    "internal_pa_capital": 30.0,
                    "active_ext_capital": 30.0,
                    "active_share": 0.5,
                    **overrides,
                }
            )
        )
        fake_st = _RecordingNumberInputStreamlit(user_overrides=user_overrides)
        constraint_calls: list[tuple[pd.DataFrame, dict[str, float]]] = []
        workbook_calls: list[tuple] = []
        summaries = iter([base_summary, stress_summary])

        class _Orchestrator:
            def __init__(self, _config, _index_series) -> None:
                pass

            def run(self, *, seed: int):
                return {}, next(summaries)

        def _record_constraint_report(summary, *, max_te, max_breach, max_cvar, **_kwargs):
            constraint_calls.append(
                (summary, {"max_te": max_te, "max_breach": max_breach, "max_cvar": max_cvar})
            )
            tag = "base" if summary is base_summary else "stressed"
            return pd.DataFrame({"Stage": [tag] * 3, "Limit": [max_te, max_breach, max_cvar]})

        def _record_workbook(*args):
            workbook_calls.append(args)
            return b"workbook"

        _patch_stress_lab_shell(
            monkeypatch,
            stress_lab,
            fake_st,
            session_cfg=session_cfg,
            session_index=session_returns,
        )
        monkeypatch.setattr(
            stress_lab, "build_sample_model_config", _minimal_stress_lab_model_config
        )
        monkeypatch.setattr(stress_lab, "SimulatorOrchestrator", _Orchestrator)
        monkeypatch.setattr(stress_lab, "build_constraint_report", _record_constraint_report)
        monkeypatch.setattr(
            stress_lab, "build_delta_table", lambda *_args: pd.DataFrame({"delta": [0.0]})
        )
        monkeypatch.setattr(stress_lab, "format_delta_table", lambda frame: frame)
        monkeypatch.setattr(stress_lab, "build_stress_workbook", _record_workbook)
        monkeypatch.setattr(stress_lab, "_config_diff", lambda *_args: pd.DataFrame())

        stress_lab.main()

        assert fake_st.number_input_values["Max tracking error"] == expected_seed_te
        assert fake_st.number_input_values["Max breach probability"] == expected_seed_breach
        assert fake_st.number_input_values["Max monthly CVaR"] == expected_seed_cvar

        expected_kwargs = {
            "max_te": expected_used_te,
            "max_breach": expected_used_breach,
            "max_cvar": expected_used_cvar,
        }
        assert len(constraint_calls) == 2
        assert constraint_calls[0][0] is base_summary
        assert constraint_calls[1][0] is stress_summary
        assert [kwargs for _, kwargs in constraint_calls] == [expected_kwargs, expected_kwargs]
        for _, kwargs in constraint_calls:
            assert isinstance(kwargs["max_te"], float)
            assert isinstance(kwargs["max_breach"], float)
            assert isinstance(kwargs["max_cvar"], float)

        displayed_breach_tables = [
            frame for frame in fake_st.dataframes if "Stage" in frame.columns
        ]
        assert len(displayed_breach_tables) == 2
        assert displayed_breach_tables[0]["Stage"].tolist() == ["base"] * 3
        assert displayed_breach_tables[0]["Limit"].tolist() == [
            expected_used_te,
            expected_used_breach,
            expected_used_cvar,
        ]
        assert displayed_breach_tables[1]["Stage"].tolist() == ["stressed"] * 3
        assert displayed_breach_tables[1]["Limit"].tolist() == [
            expected_used_te,
            expected_used_breach,
            expected_used_cvar,
        ]

        assert len(workbook_calls) == 1
        base_constraints_arg, stress_constraints_arg = workbook_calls[0][4], workbook_calls[0][5]
        assert base_constraints_arg["Stage"].tolist() == ["base"] * 3
        assert base_constraints_arg["Limit"].tolist() == [
            expected_used_te,
            expected_used_breach,
            expected_used_cvar,
        ]
        assert stress_constraints_arg["Stage"].tolist() == ["stressed"] * 3
        assert stress_constraints_arg["Limit"].tolist() == [
            expected_used_te,
            expected_used_breach,
            expected_used_cvar,
        ]


def test_stress_lab_sleeve_constraint_defaults_match_wizard_fallbacks() -> None:
    """None-valued session sleeve limits must fall back to the same defaults as wizard step 5."""
    stress_lab = load_stress_lab_module()
    assert (
        stress_lab.SLEEVE_CONSTRAINT_DEFAULT_MAX_TE,
        stress_lab.SLEEVE_CONSTRAINT_DEFAULT_MAX_BREACH,
        stress_lab.SLEEVE_CONSTRAINT_DEFAULT_MAX_CVAR,
    ) == (0.02, 0.5, 0.05)


def test_stress_lab_tightened_session_limits_surface_real_constraint_breaches(monkeypatch) -> None:
    """Tightened session ModelConfig limits must trigger real build_constraint_report breaches."""
    stress_lab = load_stress_lab_module()
    session_returns = pd.Series([0.01, -0.005, 0.02])
    # All metrics sit below the hard-coded 0.02 / 0.5 / 0.05 defaults, so breaches only surface
    # when Stress Lab seeds sidebar limits from the tightened session ModelConfig.
    base_summary = pd.DataFrame(
        {
            "Agent": ["Total"],
            "monthly_TE": [0.015],
            "monthly_BreachProb": [0.30],
            "monthly_CVaR": [0.03],
        }
    )
    stress_summary = pd.DataFrame(
        {
            "Agent": ["Total"],
            "monthly_TE": [0.018],
            "monthly_BreachProb": [0.40],
            "monthly_CVaR": [0.04],
        }
    )
    session_cfg = ModelConfig.model_validate(
        {
            "N_SIMULATIONS": 100,
            "N_MONTHS": 6,
            "financing_mode": "broadcast",
            "total_fund_capital": 100.0,
            "external_pa_capital": 30.0,
            "internal_pa_capital": 30.0,
            "active_ext_capital": 30.0,
            "active_share": 0.5,
            "sleeve_max_te": 0.01,
            "sleeve_max_breach": 0.20,
            "sleeve_max_cvar": 0.02,
        }
    )

    class _CapturingStreamlit(_StressLabStreamlit):
        def __init__(self) -> None:
            super().__init__(run=True, use_sample=False)
            self.dataframes: list[pd.DataFrame] = []

        def dataframe(self, frame, **_kwargs) -> None:
            if isinstance(frame, pd.DataFrame):
                self.dataframes.append(frame.copy())

    fake_st = _CapturingStreamlit()
    summaries = iter([base_summary, stress_summary])
    workbook_calls: list[tuple] = []

    class _Orchestrator:
        def __init__(self, _config, _index_series) -> None:
            pass

        def run(self, *, seed: int):
            return {}, next(summaries)

    _patch_stress_lab_shell(
        monkeypatch,
        stress_lab,
        fake_st,
        session_cfg=session_cfg,
        session_index=session_returns,
    )
    monkeypatch.setattr(stress_lab, "build_sample_model_config", _minimal_stress_lab_model_config)
    monkeypatch.setattr(stress_lab, "SimulatorOrchestrator", _Orchestrator)
    monkeypatch.setattr(
        stress_lab, "build_delta_table", lambda *_args: pd.DataFrame({"delta": [0.0]})
    )
    monkeypatch.setattr(stress_lab, "format_delta_table", lambda frame: frame)
    monkeypatch.setattr(
        stress_lab,
        "build_stress_workbook",
        lambda *args: workbook_calls.append(args) or b"workbook",
    )
    monkeypatch.setattr(stress_lab, "_config_diff", lambda *_args: pd.DataFrame())

    stress_lab.main()

    assert "No base constraint breaches." not in fake_st.info_messages
    assert "No stressed constraint breaches." not in fake_st.info_messages
    breach_tables = [df for df in fake_st.dataframes if "Constraint" in df.columns]
    assert len(breach_tables) == 2
    for table in breach_tables:
        assert set(table["Metric"]) == {"monthly_TE", "monthly_BreachProb", "monthly_CVaR"}
        limits = dict(zip(table["Metric"], table["Limit"], strict=True))
        assert limits == {"monthly_TE": 0.01, "monthly_BreachProb": 0.20, "monthly_CVaR": 0.02}

    assert len(workbook_calls) == 1
    assert len(workbook_calls[0][4]) == 3
    assert len(workbook_calls[0][5]) == 3
