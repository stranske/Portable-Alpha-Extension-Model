from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import pa_core.validate as validate

yaml: Any = pytest.importorskip("yaml")


def test_validate_cli_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = {
        "index": {"id": "IDX", "mu": 0.1, "sigma": 0.2},
        "assets": [{"id": "A", "mu": 0.05, "sigma": 0.1}],
        "correlations": [{"pair": ["IDX", "A"], "rho": 0.1}],
        "portfolios": [{"id": "p1", "weights": {"A": 1.0}}],
    }
    path = tmp_path / "scen.yaml"
    path.write_text(yaml.safe_dump(data))
    validate.main([str(path)])
    captured = capsys.readouterr()
    assert captured.out.strip() == "OK"
    assert captured.err == ""


def test_validate_cli_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = {
        "index": {"id": "IDX", "mu": 0.1, "sigma": 0.2},
        "assets": [{"id": "A", "mu": 0.05, "sigma": 0.1}],
        "correlations": [],
        "portfolios": [{"id": "p1", "weights": {"A": 1.0}}],
    }
    path = tmp_path / "scen.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit) as exc:
        validate.main([str(path)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "missing correlations" in captured.out


def test_validate_cli_config_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = {
        "N_SIMULATIONS": 1,
        "N_MONTHS": 1,
        "financing_mode": "broadcast",
        "mu_H": 0.04,
        "sigma_H": 0.01,
    }
    path = tmp_path / "conf.yml"
    path.write_text(yaml.safe_dump(data))
    validate.main(["--schema", "config", str(path)])
    captured = capsys.readouterr()
    assert captured.out.strip() == "OK"
    assert captured.err == ""


def test_validate_cli_config_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = {"N_SIMULATIONS": 1, "financing_mode": "broadcast"}
    path = tmp_path / "conf.yml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit) as exc:
        validate.main(["--schema", "config", str(path)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "N_MONTHS" in captured.out


def test_validate_cli_issue_2642_reproduction_typos_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression for issue #2642: typo keys must not validate as OK."""
    data = {
        "N_SIMULATIONS": 1,
        "N_MONTHS": 1,
        "financing_mode": "broadcast",
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        "fee_shedule": 2,
        "exp_return_H": [0.04, 0.05],
    }
    path = tmp_path / "typo.yml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit) as exc:
        validate.main(["--schema", "config", str(path)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "OK" not in captured.out
    assert "fee_shedule" in captured.out
    assert "fee_schedule" in captured.out
    assert "exp_return_H" in captured.out


def test_validate_cli_config_unknown_key_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = {
        "N_SIMULATIONS": 1,
        "N_MONTHS": 1,
        "financing_mode": "broadcast",
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        "fee_shedule": {"InternalPA": {"mgmt_fee_bps": 50.0}},
    }
    path = tmp_path / "conf.yml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit) as exc:
        validate.main(["--schema", "config", str(path)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "fee_shedule" in captured.out
    assert "fee_schedule" in captured.out
    assert captured.out.count("did you mean: fee_schedule?") == 1


def test_validate_cli_config_unknown_start_date_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = {
        "N_SIMULATIONS": 1,
        "N_MONTHS": 1,
        "financing_mode": "broadcast",
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        "start_date": "2020-01-01",
    }
    path = tmp_path / "conf.yml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(SystemExit) as exc:
        validate.main(["--schema", "config", str(path)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "start_date" in captured.out
    assert "not a recognized config field" in captured.out


def test_validate_cli_rejects_unknown_keys_after_load_succeeds(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Post-load raw YAML guard suggests near-miss names when load_config returns OK."""
    data = {
        "N_SIMULATIONS": 1,
        "N_MONTHS": 1,
        "financing_mode": "broadcast",
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        "fee_shedule": {"InternalPA": {"mgmt_fee_bps": 50.0}},
    }
    path = tmp_path / "conf.yml"
    path.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(validate, "load_config", lambda _path: object())
    with pytest.raises(SystemExit) as exc:
        validate.main(["--schema", "config", str(path)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert captured.out.count("did you mean: fee_schedule?") == 1


def test_print_config_key_suggestions_skips_duplicate_lines(
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw = {"fee_shedule": {}}
    suggestion = "Unknown key 'fee_shedule'; did you mean: fee_schedule?"
    validate._print_config_key_suggestions(raw, exc_text=suggestion)
    assert capsys.readouterr().out == ""


def test_validate_cli_config_ok_with_calibration_metadata(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = {
        "N_SIMULATIONS": 1,
        "N_MONTHS": 1,
        "financing_mode": "broadcast",
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        "calibration": {"settings": {}, "series": {}, "correlations": []},
    }
    path = tmp_path / "conf.yml"
    path.write_text(yaml.safe_dump(data))
    validate.main(["--schema", "config", str(path)])
    captured = capsys.readouterr()
    assert captured.out.strip() == "OK"
