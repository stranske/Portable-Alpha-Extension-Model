from __future__ import annotations

from typing import Dict

import pytest
import yaml

from pa_core.config import ConfigError, load_config


def base_config() -> Dict[str, object]:
    return {
        "N_SIMULATIONS": 1000,
        "N_MONTHS": 12,
        "financing_mode": "broadcast",
        "analysis_mode": "returns",
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
    }


def test_financing_model_rejects_unknown_value() -> None:
    config_data = base_config()
    config_data["financing_model"] = "invalid"

    with pytest.raises(ValueError, match="financing_model must be one of"):
        load_config(config_data)


def test_financing_mode_is_required() -> None:
    """financing_mode should be explicitly configured."""
    config_data = base_config()
    config_data.pop("financing_mode")

    with pytest.raises(ValueError, match="financing_mode"):
        load_config(config_data)


def test_financing_model_schedule_requires_path() -> None:
    config_data = base_config()
    config_data["financing_model"] = "schedule"

    with pytest.raises(ValueError, match="financing_schedule_path required"):
        load_config(config_data)


def test_financing_schedule_path_resolves_relative(tmp_path) -> None:
    schedule_path = tmp_path / "schedule.csv"
    schedule_path.write_text("term,multiplier\n1,2\n")

    config_data = base_config()
    config_data["financing_model"] = "schedule"
    config_data["financing_schedule_path"] = "schedule.csv"

    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config_data))

    cfg = load_config(config_path)
    assert cfg.financing_schedule_path == schedule_path.resolve()


def test_backend_validation_rejects_unknown_backend() -> None:
    config_data = base_config()
    config_data["backend"] = "cuda"

    with pytest.raises(ValueError, match="backend must be one of"):
        load_config(config_data)


def test_analysis_mode_validation_rejects_unknown_mode() -> None:
    config_data = base_config()
    config_data["analysis_mode"] = "mystery"

    with pytest.raises(ValueError, match="analysis_mode must be one of"):
        load_config(config_data)


def test_share_weights_must_sum_to_one() -> None:
    config_data = base_config()
    config_data["w_beta_H"] = 0.7
    config_data["w_alpha_H"] = 0.7

    with pytest.raises(ValueError, match="w_beta_H and w_alpha_H must sum to 1"):
        load_config(config_data)


def test_theta_extpa_bounds_validation() -> None:
    config_data = base_config()
    config_data["theta_extpa"] = -0.1

    with pytest.raises(ValueError, match="theta_extpa must be between 0 and 1"):
        load_config(config_data)


def test_share_inputs_normalize_percent_values() -> None:
    config_data = base_config()
    config_data["active_share"] = 50.0
    config_data["theta_extpa"] = 80.0

    cfg = load_config(config_data)

    assert cfg.active_share == pytest.approx(0.5)
    assert cfg.theta_extpa == pytest.approx(0.8)


def test_share_inputs_accept_active_share_alias() -> None:
    config_data = base_config()
    config_data["Active share"] = 50.0

    cfg = load_config(config_data)

    assert cfg.active_share == pytest.approx(0.5)


def test_risk_metrics_must_include_terminal_shortfallprob() -> None:
    config_data = base_config()
    config_data["risk_metrics"] = ["Return", "Risk"]

    with pytest.raises(ValueError, match="risk_metrics must include terminal_ShortfallProb"):
        load_config(config_data)


def test_load_config_raises_for_missing_file(tmp_path) -> None:
    missing_path = tmp_path / "missing.yaml"

    with pytest.raises(FileNotFoundError, match="Config file not found"):
        load_config(missing_path)


def test_load_config_invalid_yaml_raises_config_error(tmp_path) -> None:
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text("bad: [")

    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(bad_path)


def test_load_config_ignores_calibration_metadata() -> None:
    config_data = base_config()
    config_data["calibration"] = {
        "settings": {"mean_shrinkage": 0.0},
        "series": {},
        "correlations": [],
    }
    load_config(config_data)


def test_unknown_config_keys_rejected() -> None:
    config_data = base_config()
    config_data["fee_shedule"] = {"InternalPA": {"mgmt_fee_bps": 50.0}}
    with pytest.raises(ValueError, match="fee_shedule") as exc_info:
        load_config(config_data)
    assert "fee_schedule" in str(exc_info.value)

    config_data = base_config()
    config_data["start_date"] = "2020-01-01"
    with pytest.raises(ValueError, match="start_date") as exc_info:
        load_config(config_data)
    assert "not a recognized config field" in str(exc_info.value)


def test_unknown_config_keys_near_miss_suggestions() -> None:
    from pa_core.config import suggest_config_key_corrections, unknown_config_keys

    config_data = base_config()
    config_data["fee_shedule"] = {}
    unknown = unknown_config_keys(config_data)
    assert unknown == ["fee_shedule"]
    lines = suggest_config_key_corrections(unknown)
    assert lines == ["Unknown key 'fee_shedule'; did you mean: fee_schedule?"]


def test_load_config_missing_required_field_raises_value_error() -> None:
    config_data = {
        "N_SIMULATIONS": 1000,
        "analysis_mode": "returns",
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
    }

    with pytest.raises(ValueError, match="Number of months"):
        load_config(config_data)
