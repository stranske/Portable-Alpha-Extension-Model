from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _run_convert(argv_tail: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(_repo_root())}
    return subprocess.run(
        [sys.executable, *argv_tail],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize(
    "argv_tail",
    [
        ["-m", "pa_core.pa", "convert"],
        [str(_repo_root() / "pa_core" / "pa.py"), "convert"],
    ],
)
def test_convert_cli_as_script_and_module(tmp_path: Path, argv_tail: list[str]) -> None:
    csv_path = _repo_root() / "templates" / "parameters_template.csv"
    out_path = tmp_path / "params.yml"
    result = _run_convert([*argv_tail, str(csv_path), str(out_path)], cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert out_path.is_file()
    assert out_path.stat().st_size > 0


def test_convert_cli_module_and_script_yield_identical_yaml(tmp_path: Path) -> None:
    """Module and script-path entrypoints should emit the same YAML for the same CSV."""
    csv_path = _repo_root() / "templates" / "parameters_template.csv"
    module_out = tmp_path / "module.yml"
    script_out = tmp_path / "script.yml"
    module = _run_convert(
        ["-m", "pa_core.pa", "convert", str(csv_path), str(module_out)],
        cwd=tmp_path,
    )
    script = _run_convert(
        [str(_repo_root() / "pa_core" / "pa.py"), "convert", str(csv_path), str(script_out)],
        cwd=tmp_path,
    )
    assert module.returncode == 0, module.stderr
    assert script.returncode == 0, script.stderr
    module_hash = hashlib.sha256(module_out.read_bytes()).hexdigest()
    script_hash = hashlib.sha256(script_out.read_bytes()).hexdigest()
    assert module_hash == script_hash


def test_convert_cli_as_script_from_repo_root_without_pythonpath(tmp_path: Path) -> None:
    """Match README: ``python pa_core/pa.py convert`` from the repo root without PYTHONPATH."""
    root = _repo_root()
    csv_path = root / "templates" / "parameters_template.csv"
    out_path = tmp_path / "params.yml"
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(root / "pa_core" / "pa.py"), "convert", str(csv_path), str(out_path)],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert out_path.is_file()
    assert out_path.stat().st_size > 0
