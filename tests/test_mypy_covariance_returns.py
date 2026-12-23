"""Guard covariance conversion helpers against mypy no-any-return on numpy ops."""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pytest
from packaging.version import Version

from pa_core.config import MONTHS_PER_YEAR, annual_cov_to_monthly
from pa_core.units import convert_covariance
from tests.conftest import create_venv_with_pip

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_ROOT = Path(__file__).resolve().parent / "fixtures" / "mypy_covariance_returns"
MYPY_FIXTURE_INI = FIXTURE_ROOT / "mypy.ini"
_SYNC_MYPY = Version("2.5.0")
_COVARIANCE_NO_ANY_SITES = (
    "pa_core/config.py:62:",
    "pa_core/units.py:197:",
    "pa_core/units.py:200:",
)
_NO_ANY_RETURN = (
    'error: Returning Any from function declared to return "ndarray[tuple[Any, ...], dtype[Any]]"  '
    "[no-any-return]"
)


@pytest.fixture(scope="session")
def mypy_250_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated interpreter with mypy 2.5.0 only; never mutates the CI/dev environment."""
    before = Version(importlib.metadata.version("mypy"))
    venv_dir = tmp_path_factory.mktemp("mypy-250-proof")
    python, pip = create_venv_with_pip(venv_dir)
    pip_env = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    subprocess.run(
        [*pip, "install", "--quiet", "mypy==2.5.0", "numpy"],
        env=pip_env,
        check=True,
    )
    version_out = subprocess.run(
        [str(python), "-m", "mypy", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    version_text = version_out.stdout + version_out.stderr
    version_match = re.search(r"mypy (\d+\.\d+\.\d+)", version_text)
    assert version_match is not None, version_text
    assert Version(version_match.group(1)) >= _SYNC_MYPY
    after = Version(importlib.metadata.version("mypy"))
    assert after == before
    return python


def _mypy_version_from_autofix_env(env_text: str) -> str:
    match = re.search(r"^MYPY_VERSION=(.+)$", env_text, re.MULTILINE)
    assert match is not None, "MYPY_VERSION missing from autofix-versions.env"
    return match.group(1).strip()


def _mypy_version_from_pyproject(pyproject_text: str) -> str:
    data = tomllib.loads(pyproject_text)
    dev_deps = data["project"]["optional-dependencies"]["dev"]
    mypy_dep = next(dep for dep in dev_deps if dep.startswith("mypy=="))
    return mypy_dep.removeprefix("mypy==")


def _mypy_version_from_requirements_dev(requirements_text: str) -> str:
    match = re.search(r"^mypy==(\S+)", requirements_text, re.MULTILINE)
    assert match is not None, "mypy pin missing from requirements-dev.txt"
    return match.group(1)


def _mypy_pin_triplet(repo_root: Path) -> tuple[str, str, str]:
    env_pin = _mypy_version_from_autofix_env(
        (repo_root / ".github/workflows/autofix-versions.env").read_text(encoding="utf-8")
    )
    pyproject_pin = _mypy_version_from_pyproject(
        (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    )
    requirements_pin = _mypy_version_from_requirements_dev(
        (repo_root / "requirements-dev.txt").read_text(encoding="utf-8")
    )
    return env_pin, pyproject_pin, requirements_pin


def _assert_mypy_pins_aligned(repo_root: Path) -> str:
    env_pin, pyproject_pin, requirements_pin = _mypy_pin_triplet(repo_root)
    assert env_pin == pyproject_pin == requirements_pin, (
        env_pin,
        pyproject_pin,
        requirements_pin,
    )
    return env_pin


def _run_fixture_mypy(
    python: Path, fixture_dir: Path, *targets: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            str(python),
            "-m",
            "mypy",
            *targets,
            "--config-file",
            str(MYPY_FIXTURE_INI),
            "--show-error-codes",
        ],
        cwd=fixture_dir,
        capture_output=True,
        text=True,
        check=False,
    )


def test_mypy_ci_pin_contract_sources_agree() -> None:
    """Autofix, pyproject, and requirements-dev declare the same mypy pin."""
    version = _assert_mypy_pins_aligned(ROOT)
    assert Version(version) >= _SYNC_MYPY, (
        f"Current mypy pin ({version}) is below the sync target ({_SYNC_MYPY})"
    )

def test_mypy_ci_pin_contract_explicit_250() -> None:
    """Regression for #2623: consumer pins must align with Workflows sync target (2.5.0)."""
    env_pin, pyproject_pin, requirements_pin = _mypy_pin_triplet(ROOT)
    assert Version(env_pin) == Version(pyproject_pin) == Version(requirements_pin) == _SYNC_MYPY, (
        env_pin,
        pyproject_pin,
        requirements_pin,
        _SYNC_MYPY,
    )


@pytest.mark.parametrize("fixture_dir", ["aligned_241", "aligned_250"])
def test_mypy_pin_sync_fixture_green(fixture_dir: str) -> None:
    """Aligned miniature pin trees pass for both current and future sync targets."""
    _assert_mypy_pins_aligned(FIXTURE_ROOT / "pin_sync" / fixture_dir)


def test_mypy_pin_sync_fixture_red_mismatch() -> None:
    """A mismatched miniature pin tree fails the alignment contract."""
    fixture_root = FIXTURE_ROOT / "pin_sync" / "mismatched"
    env_pin, pyproject_pin, requirements_pin = _mypy_pin_triplet(fixture_root)
    assert len({env_pin, pyproject_pin, requirements_pin}) > 1
    with pytest.raises(AssertionError):
        _assert_mypy_pins_aligned(fixture_root)


def test_mypy_25_fixture_snippets_fail_without_casts(mypy_250_python: Path) -> None:
    broken = FIXTURE_ROOT / "without_cast"
    completed = _run_fixture_mypy(
        mypy_250_python,
        broken,
        "config_snippet.py",
        "units_snippet.py",
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, output
    assert output.count(_NO_ANY_RETURN) == 2
    assert "config_snippet.py:11:" in output
    assert "units_snippet.py:11:" in output


def test_mypy_25_fixture_snippets_pass_with_casts(mypy_250_python: Path) -> None:
    fixed = FIXTURE_ROOT / "with_cast"
    completed = _run_fixture_mypy(
        mypy_250_python,
        fixed,
        "config_snippet.py",
        "units_snippet.py",
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    assert "no-any-return" not in output


def test_covariance_unit_helpers_pass_mypy_25_no_any_return(mypy_250_python: Path) -> None:
    """Regression for sync-core finding on annual_cov_to_monthly / convert_covariance."""
    completed = subprocess.run(
        [
            str(mypy_250_python),
            "-m",
            "mypy",
            "pa_core/config.py",
            "pa_core/units.py",
            "--config-file",
            "pyproject.toml",
            "--follow-imports=skip",
            "--show-error-codes",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + completed.stderr
    covariance_hits = [
        line
        for line in output.splitlines()
        if "[no-any-return]" in line and any(site in line for site in _COVARIANCE_NO_ANY_SITES)
    ]
    assert not covariance_hits, output


def test_annual_cov_to_monthly_divides_by_twelve() -> None:
    annual = np.array([[12.0, 6.0], [6.0, 24.0]])
    monthly = annual_cov_to_monthly(annual)
    np.testing.assert_allclose(monthly, annual / MONTHS_PER_YEAR)


def test_convert_covariance_annual_to_monthly_matches_helper() -> None:
    annual = np.eye(2) * MONTHS_PER_YEAR
    converted = convert_covariance(annual, from_unit="annual", to_unit="monthly")
    np.testing.assert_allclose(converted, np.eye(2))
