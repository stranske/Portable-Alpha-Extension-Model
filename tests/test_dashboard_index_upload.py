"""Dashboard index CSV uploads should follow core Monthly_TR column selection."""

from __future__ import annotations

import io
import runpy

REPRODUCTION_INDEX_CSV_BYTES = (
    b"Date,Return,Monthly_TR\n" b"2026-01-31,0.99,0.01\n" b"2026-02-28,0.88,0.005\n"
)

EXPECTED_MONTHLY_TR_RETURNS = [0.01, 0.005]


def test_utils_load_index_returns_from_bytes_prefers_monthly_tr() -> None:
    """Shared dashboard helper must use core Monthly_TR selection, not first numeric column."""
    from dashboard.utils import load_index_returns_from_bytes

    assert (
        load_index_returns_from_bytes(REPRODUCTION_INDEX_CSV_BYTES).tolist()
        == EXPECTED_MONTHLY_TR_RETURNS
    )


def test_stress_lab_and_grid_prefer_monthly_tr_column() -> None:
    """Stress Lab and Scenario Grid must not take the first numeric Return column."""
    upload = io.BytesIO(REPRODUCTION_INDEX_CSV_BYTES)
    expected = EXPECTED_MONTHLY_TR_RETURNS

    stress_lab = runpy.run_path("dashboard/pages/6_Stress_Lab.py")
    assert (
        stress_lab["_read_index_csv"](io.BytesIO(REPRODUCTION_INDEX_CSV_BYTES)).tolist() == expected
    )

    grid = runpy.run_path("dashboard/pages/5_Scenario_Grid.py")
    assert grid["_read_index_csv"](upload).tolist() == expected

    wizard = runpy.run_path("dashboard/pages/3_Scenario_Wizard.py")
    assert wizard["_read_index_csv_bytes"](REPRODUCTION_INDEX_CSV_BYTES).tolist() == expected
