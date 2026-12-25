from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import pa_core.pa as pa_module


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


def test_bootstrap_script_entrypoint_warns_on_resolve_error(monkeypatch, capsys) -> None:
    """When Path(entry).resolve() raises OSError, _bootstrap_script_entrypoint
    should retain the entry and emit a warning to stderr."""
    dummy_entry = "/nonexistent/path/that/causes/oserror"
    original_path = sys.path.copy()
    original_package = pa_module.__package__
    
    # Set up conditions for bootstrap to run: __package__ must be None or ""
    monkeypatch.setattr(pa_module, "__package__", None)
    
    # Add dummy entry to sys.path
    sys.path.insert(0, dummy_entry)
    
    # Mock Path.resolve to raise OSError for the dummy entry
    original_resolve = Path.resolve
    def mock_resolve(self):
        if str(self) == dummy_entry:
            raise OSError("mocked resolve error")
        return original_resolve(self)
    
    monkeypatch.setattr(Path, "resolve", mock_resolve)
    
    # Call the function
    pa_module._bootstrap_script_entrypoint()
    
    # Entry should still be in sys.path (cleanup continues after OSError)
    assert dummy_entry in sys.path
    
    # Warning should be in stderr
    captured = capsys.readouterr()
    assert f"failed to resolve sys.path entry {dummy_entry!r}" in captured.err
    assert "mocked resolve error" in captured.err
    
    # Restore original state
    sys.path[:] = original_path
    monkeypatch.setattr(pa_module, "__package__", original_package)
    monkeypatch.setattr(Path, "resolve", original_resolve)
