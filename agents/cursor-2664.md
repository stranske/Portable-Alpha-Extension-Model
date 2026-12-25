<!-- bootstrap for cursor on issue #2664 run:51802710987-1 -->

## Verification (keepalive)

- **Named test:** `pytest tests/test_dashboard_index_upload.py::test_stress_lab_and_grid_prefer_monthly_tr_column -m "not slow"` — PASS (loads `[0.01, 0.005]` from reproduction CSV on Stress Lab, Scenario Grid, and Wizard).
- **Deliberate-break:** temporarily restored first-numeric-column `_read_index_csv` in `6_Stress_Lab.py` → same test FAILED with `[0.99, 0.88]` vs expected → reverted before commit.