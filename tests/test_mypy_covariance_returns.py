"""Guard covariance conversion helpers against mypy 2.5+ no-any-return on numpy ops."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from packaging.version import Version

from pa_core.config import MONTHS_PER_YEAR, annual_cov_to_monthly
from pa_core.units import convert_covariance

ROOT = Path(__file__).resolve().parents[1]


def _mypy_version() -> Version:
    import importlib.metadata

    return Version(importlib.metadata.version("mypy"))


@pytest.mark.skipif(
    _mypy_version() < Version("2.5.0"),
    reason="numpy no-any-return regression is enforced by mypy 2.5+",
)
def test_covariance_unit_helpers_pass_mypy_no_any_return() -> None:
    """Regression for sync-core finding on annual_cov_to_monthly / convert_covariance."""
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy",
            "pa_core/config.py",
            "pa_core/units.py",
            "--config-file",
            "pyproject.toml",
            "--show-error-codes",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    assert "no-any-return" not in output


def test_annual_cov_to_monthly_divides_by_twelve() -> None:
    annual = np.array([[12.0, 6.0], [6.0, 24.0]])
    monthly = annual_cov_to_monthly(annual)
    np.testing.assert_allclose(monthly, annual / MONTHS_PER_YEAR)


def test_convert_covariance_annual_to_monthly_matches_helper() -> None:
    annual = np.eye(2) * MONTHS_PER_YEAR
    converted = convert_covariance(annual, from_unit="annual", to_unit="monthly")
    np.testing.assert_allclose(converted, np.eye(2))
