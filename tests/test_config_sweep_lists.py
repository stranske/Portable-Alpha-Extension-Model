from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from pa_core.config import ModelConfig, load_config
from pa_core.sweep import generate_parameter_combinations


def _base_config(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "N_SIMULATIONS": 100,
        "N_MONTHS": 12,
        "financing_mode": "broadcast",
        "total_fund_capital": 300.0,
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
    }
    data.update(overrides)
    return data


def test_documented_capital_list_runs_or_rejects_clearly() -> None:
    """Capital lists and exp_return_H lists must fail with structured validation errors, never TypeError or silent ignore."""
    capital_cfg = _base_config(
        analysis_mode="capital",
        external_pa_capital=[80, 100],
        active_ext_capital=[20, 40],
        internal_pa_capital=[100],
    )
    with pytest.raises(ValueError) as capital_exc:
        load_config(capital_cfg)
    capital_msg = str(capital_exc.value)
    assert "external_pa_capital" in capital_msg
    assert "active_ext_capital" in capital_msg
    assert "internal_pa_capital" in capital_msg
    assert "sweep:" in capital_msg

    returns_cfg = _base_config(
        analysis_mode="returns",
        exp_return_H=[0.04, 0.05],
    )
    with pytest.raises(ValueError) as returns_exc:
        load_config(returns_cfg)
    returns_msg = str(returns_exc.value)
    assert "exp_return_H" in returns_msg
    assert "mu_H_annual" in returns_msg
    assert "sweep:" in returns_msg

    returns_with_vol_cfg = _base_config(
        analysis_mode="returns",
        exp_return_H=[0.04, 0.05],
        vol_H=[0.01],
    )
    with pytest.raises(ValueError) as returns_vol_exc:
        load_config(returns_with_vol_cfg)
    returns_vol_msg = str(returns_vol_exc.value)
    assert "exp_return_H" in returns_vol_msg
    assert "mu_H_annual" in returns_vol_msg
    assert "vol_H" in returns_vol_msg
    assert "sigma_H_annual" in returns_vol_msg
    assert "sweep:" in returns_vol_msg


@pytest.mark.parametrize(
    ("raw_key", "canonical_field", "value"),
    [
        ("external_pa_capital", "external_pa_capital", [80, 100]),
        ("External PA capital (mm)", "external_pa_capital", [80, 100]),
        ("active_ext_capital", "active_ext_capital", [20, 40]),
        ("internal_pa_capital", "internal_pa_capital", [100]),
        ("total_fund_capital", "total_fund_capital", [300, 400]),
        ("theta_extpa", "theta_extpa", [0.4, 0.6]),
        ("active_share", "active_share", [0.5, 0.7]),
        ("w_beta_H", "w_beta_H", [0.4, 0.6]),
        ("w_alpha_H", "w_alpha_H", [0.4, 0.6]),
    ],
)
def test_compile_agent_config_rejects_list_values_clearly(
    raw_key: str, canonical_field: str, value: list[float]
) -> None:
    """compile_agent_config raises a structured ValueError (not TypeError) naming the field and sweep: fix."""
    payload = _base_config(**{raw_key: value})
    with pytest.raises(ValueError) as exc_info:
        ModelConfig.compile_agent_config(payload)
    msg = str(exc_info.value)
    assert raw_key in msg
    assert canonical_field in msg
    assert "sweep:" in msg


@pytest.mark.parametrize(
    ("raw_key", "canonical_field", "value"),
    [
        ("mu_H_annual", "mu_H", [0.04, 0.05]),
        ("sigma_H_annual", "sigma_H", [0.01, 0.02]),
        ("mu_H_monthly", "mu_H", [0.003, 0.004]),
        ("mu_H", "mu_H", [0.04, 0.05]),
        ("rho_idx_H", "rho_idx_H", [0.05, 0.10]),
        ("volatility_multiple", "volatility_multiple", [1.5, 2.0]),
    ],
)
def test_scalar_config_fields_reject_list_values_with_sweep_pointer(
    raw_key: str, canonical_field: str, value: list[float]
) -> None:
    """Scalar return/risk fields reject list shorthand with field name and sweep: pointer."""
    with pytest.raises(ValueError) as exc_info:
        load_config(_base_config(**{raw_key: value}))
    msg = str(exc_info.value)
    assert raw_key in msg
    assert canonical_field in msg
    assert "sweep:" in msg


@pytest.mark.parametrize(
    ("alias_key", "expected_target", "value"),
    [
        ("exp_return_H", "mu_H_annual", [0.04, 0.05]),
        ("exp_return_H", "mu_H_annual", 0.04),
        ("exp_return_E", "mu_E_annual", [0.05, 0.06]),
        ("exp_return_M", "mu_M_annual", [0.03, 0.04]),
        ("vol_H", "sigma_H_annual", [0.01, 0.02]),
        ("vol_E", "sigma_E_annual", [0.02, 0.03]),
        ("vol_M", "sigma_M_annual", [0.02, 0.03]),
        ("external_pa_alpha_fraction", "theta_extpa", [0.4, 0.6]),
        ("vol_mult", "sd_multiple_min", [1.5, 2.0, 2.5]),
        ("vol_mult", "sd_multiple_min", 2.0),
    ],
)
def test_forbidden_guide_aliases_rejected_explicitly(
    alias_key: str, expected_target: str, value: Any
) -> None:
    """Legacy UserGuide aliases are explicitly forbidden and point to the canonical schema."""
    with pytest.raises(ValueError) as exc_info:
        load_config(_base_config(**{alias_key: value}))
    msg = str(exc_info.value)
    assert alias_key in msg
    assert expected_target in msg
    assert "sweep:" in msg

    with pytest.raises(ValidationError) as direct_exc:
        ModelConfig(**_base_config(**{alias_key: value}))
    direct_msg = str(direct_exc.value)
    assert alias_key in direct_msg
    assert expected_target in direct_msg


@pytest.mark.parametrize(
    ("alias_key", "expected_target"),
    [
        ("exp_return_H", "mu_H_annual"),
        ("vol_H", "sigma_H_annual"),
        ("external_pa_alpha_fraction", "theta_extpa"),
        ("vol_mult", "sd_multiple_min"),
    ],
)
def test_sweep_block_forbids_legacy_aliases(alias_key: str, expected_target: str) -> None:
    """sweep.parameters also rejects legacy guide aliases rather than silently ignoring them."""
    cfg_data = _base_config(
        sweep={
            "method": "grid",
            "parameters": {alias_key: {"values": [1.0, 2.0]}},
        }
    )
    with pytest.raises(ValueError) as exc_info:
        load_config(cfg_data)
    msg = str(exc_info.value)
    assert alias_key in msg
    assert expected_target in msg


def test_supported_sweep_configs_generate_expected_combinations() -> None:
    """Documented sweep: blocks and mode range configs load cleanly and produce the expected grids."""
    capital_cfg = load_config(
        _base_config(
            analysis_mode="capital",
            sweep={
                "method": "grid",
                "parameters": {
                    "external_pa_capital": {"values": [80, 100]},
                    "active_ext_capital": {"values": [20, 40]},
                    "internal_pa_capital": {"values": [100]},
                },
            },
        )
    )
    assert len(list(generate_parameter_combinations(capital_cfg))) == 4

    alpha_cfg = load_config(
        _base_config(
            analysis_mode="alpha_shares",
            sweep={
                "method": "grid",
                "parameters": {
                    "theta_extpa": {"values": [0.4, 0.6]},
                    "active_share": {"values": [0.5, 0.7]},
                },
            },
        )
    )
    assert len(list(generate_parameter_combinations(alpha_cfg))) == 4

    vol_cfg = load_config(
        _base_config(
            analysis_mode="vol_mult",
            sd_multiple_min=1.5,
            sd_multiple_max=2.5,
            sd_multiple_step=0.5,
        )
    )
    assert len(list(generate_parameter_combinations(vol_cfg))) == 3

    returns_cfg = load_config(
        _base_config(
            analysis_mode="returns",
            mu_H_annual=0.04,
            sigma_H_annual=0.01,
            in_house_return_min_pct=4.0,
            in_house_return_max_pct=5.0,
            in_house_return_step_pct=1.0,
            in_house_vol_min_pct=1.0,
            in_house_vol_max_pct=1.0,
            in_house_vol_step_pct=1.0,
            alpha_ext_return_min_pct=5.0,
            alpha_ext_return_max_pct=5.0,
            alpha_ext_return_step_pct=1.0,
            alpha_ext_vol_min_pct=2.0,
            alpha_ext_vol_max_pct=2.0,
            alpha_ext_vol_step_pct=1.0,
        )
    )
    assert len(list(generate_parameter_combinations(returns_cfg))) == 2


def test_validate_cli_accepts_params_template_with_explicit_annual_keys(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """pa validate --schema config recognizes explicit *_annual keys such as mu_H_annual."""
    import pa_core.validate as validate

    template = Path("config/params_template.yml")
    validate.main(["--schema", "config", str(template)])
    captured = capsys.readouterr()
    assert captured.out.strip() == "OK"
