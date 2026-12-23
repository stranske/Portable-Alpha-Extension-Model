"""Guard covariance conversion helpers against mypy no-any-return on numpy ops."""

from __future__ import annotations

import importlib.metadata
import subprocess
import sys
from pathlib import Path

import numpy as np
from packaging.version import Version
from pa_core.config import MONTHS_PER_YEAR, annual_cov_to_monthly
from pa_core.units import convert_covariance

ROOT = Path(__file__).resolve().parents[1]
_SYNC_MYPY_MIN = Version("2.5.0")


def _ensure_mypy_for_sync_regression() -> None:
    """Use mypy 2.5+ so no-any-return on numpy ops matches sync PR #2611."""
    try:
        if Version(importlib.metadata.version("mypy")) >= _SYNC_MYPY_MIN:
            return
    except importlib.metadata.PackageNotFoundError:
        pass
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "mypy==2.5.0"],
        check=True,
        capture_output=True,
        text=True,
    )


def test_covariance_unit_helpers_pass_mypy_no_any_return() -> None:
    """Regression for sync-core finding on annual_cov_to_monthly / convert_covariance."""
    _ensure_mypy_for_sync_regression()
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
