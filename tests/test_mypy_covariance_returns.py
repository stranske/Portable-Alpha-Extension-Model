"""Guard covariance conversion helpers against mypy 2.5+ no-any-return on numpy ops."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from packaging.version import Version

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
