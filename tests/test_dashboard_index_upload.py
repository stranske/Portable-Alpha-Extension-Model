"""Dashboard index CSV uploads should follow core Monthly_TR column selection."""

from __future__ import annotations

import importlib.util
import io
import runpy
from pathlib import Path

REPRODUCTION_INDEX_CSV_BYTES = (
    b"Date,Return,Monthly_TR\n" b"2026-01-31,0.99,0.01\n" b"2026-02-28,0.88,0.005\n"
)


def _load_stress_lab_module():
    module_path = Path(__file__).parent.parent / "dashboard" / "pages" / "6_Stress_Lab.py"
    spec = importlib.util.spec_from_file_location("stress_lab", module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load stress_lab module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stress_lab_and_grid_prefer_monthly_tr_column() -> None:
    """Stress Lab and Scenario Grid must not take the first numeric Return column."""
    upload = io.BytesIO(REPRODUCTION_INDEX_CSV_BYTES)
    expected = [0.01, 0.005]

    stress_lab = _load_stress_lab_module()
    assert stress_lab._read_index_csv(io.BytesIO(REPRODUCTION_INDEX_CSV_BYTES)).tolist() == expected

    grid = runpy.run_path("dashboard/pages/5_Scenario_Grid.py")
    assert grid["_read_index_csv"](upload).tolist() == expected

    wizard = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
    assert wizard["_read_index_csv_bytes"](REPRODUCTION_INDEX_CSV_BYTES).tolist() == expected
