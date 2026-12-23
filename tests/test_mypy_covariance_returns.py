"""Guard covariance conversion helpers against mypy no-any-return on numpy ops."""

from __future__ import annotations

import importlib.metadata
import os
import re
import subprocess
import sys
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


def _interpreter_has_mypy_250_and_numpy() -> bool:
    """Return True when the active interpreter already has mypy >= 2.5.0 and numpy."""
    try:
        mypy_version = Version(importlib.metadata.version("mypy"))
        importlib.metadata.version("numpy")
    except importlib.metadata.PackageNotFoundError:
        return False
    return mypy_version >= _SYNC_MYPY


@pytest.fixture(scope="session")
def mypy_250_python(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """mypy >= 2.5.0 interpreter; reuses sys.executable when available, else an isolated venv."""
    if _interpreter_has_mypy_250_and_numpy():
        return Path(sys.executable)

    try:
        before: Version | None = Version(importlib.metadata.version("mypy"))
    except importlib.metadata.PackageNotFoundError:
        before = None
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
    try:
        after: Version | None = Version(importlib.metadata.version("mypy"))
    except importlib.metadata.PackageNotFoundError:
        after = None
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


def _run_mypy(
    python: Path,
    cache_dir: Path,
    *,
    cwd: Path,
    args: list[str],
) -> subprocess.CompletedProcess[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [
            str(python),
            "-m",
            "mypy",
            *args,
            "--cache-dir",
            str(cache_dir),
        ],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_fixture_mypy(
    python: Path,
    cache_dir: Path,
    fixture_dir: Path,
    *targets: str,
) -> subprocess.CompletedProcess[str]:
    return _run_mypy(
        python,
        cache_dir,
        cwd=fixture_dir,
        args=[
            *targets,
            "--config-file",
            str(MYPY_FIXTURE_INI),
            "--show-error-codes",
        ],
    )


@pytest.mark.parametrize(
    ("versions", "expected"),
    [
        ({"mypy": "2.5.0", "numpy": "2.2.0"}, True),
        ({"mypy": "2.6.0", "numpy": "2.2.0"}, True),
        ({"mypy": "2.4.1", "numpy": "2.2.0"}, False),
        ({"mypy": "2.5.0"}, False),
        ({"numpy": "2.2.0"}, False),
    ],
)
def test_interpreter_has_mypy_250_and_numpy(
    monkeypatch: pytest.MonkeyPatch, versions: dict[str, str], expected: bool
) -> None:
    """Short-circuit helper requires mypy >= 2.5.0 and numpy in the active interpreter."""

    def fake_version(package: str) -> str:
        if package not in versions:
            raise importlib.metadata.PackageNotFoundError(package)
        return versions[package]

    monkeypatch.setattr(importlib.metadata, "version", fake_version)
    assert _interpreter_has_mypy_250_and_numpy() is expected


def test_mypy_250_python_reuses_active_interpreter_when_eligible(mypy_250_python: Path) -> None:
    """Session fixture short-circuits to sys.executable when mypy >= 2.5.0 and numpy are present."""
    if _interpreter_has_mypy_250_and_numpy():
        assert mypy_250_python == Path(sys.executable)


def test_mypy_ci_pin_contract_sources_agree() -> None:
    """Autofix, pyproject, and requirements-dev declare the same mypy pin."""
    _assert_mypy_pins_aligned(ROOT)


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


def test_mypy_25_fixture_snippets_fail_without_casts(mypy_250_python: Path, tmp_path: Path) -> None:
    broken = FIXTURE_ROOT / "without_cast"
    cache_dir = tmp_path / "mypy-cache-without-cast"
    completed = _run_fixture_mypy(
        mypy_250_python,
        cache_dir,
        broken,
        "config_snippet.py",
        "units_snippet.py",
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, output
    assert output.count("[no-any-return]") == 2
    assert "config_snippet.py:11:" in output
    assert "units_snippet.py:11:" in output
    assert any(cache_dir.iterdir())
    assert not (broken / ".mypy_cache").exists()


def test_mypy_25_fixture_snippets_pass_with_casts(mypy_250_python: Path, tmp_path: Path) -> None:
    fixed = FIXTURE_ROOT / "with_cast"
    cache_dir = tmp_path / "mypy-cache-with-cast"
    completed = _run_fixture_mypy(
        mypy_250_python,
        cache_dir,
        fixed,
        "config_snippet.py",
        "units_snippet.py",
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    assert "no-any-return" not in output
    assert any(cache_dir.iterdir())
    assert not (fixed / ".mypy_cache").exists()


def test_covariance_unit_helpers_pass_mypy_25_no_any_return(
    mypy_250_python: Path, tmp_path: Path
) -> None:
    """Regression for sync-core finding on annual_cov_to_monthly / convert_covariance."""
    cache_dir = tmp_path / "mypy-cache-pa-core"
    completed = _run_mypy(
        mypy_250_python,
        cache_dir,
        cwd=ROOT,
        args=[
            "pa_core",
            "--config-file",
            "pyproject.toml",
            "--python-executable",
            sys.executable,
            "--show-error-codes",
        ],
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode == 0, output
    assert any(cache_dir.iterdir())


def test_annual_cov_to_monthly_divides_by_twelve() -> None:
    annual = np.array([[12.0, 6.0], [6.0, 24.0]])
    monthly = annual_cov_to_monthly(annual)
    np.testing.assert_allclose(monthly, annual / MONTHS_PER_YEAR)


def test_convert_covariance_annual_to_monthly_matches_helper() -> None:
    annual = np.eye(2) * MONTHS_PER_YEAR
    converted = convert_covariance(annual, from_unit="annual", to_unit="monthly")
    np.testing.assert_allclose(converted, np.eye(2))
