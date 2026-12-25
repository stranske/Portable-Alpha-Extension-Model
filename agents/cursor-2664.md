# Issue 2664 — dashboard index upload loader

## Verification (2026-12-25 keepalive)

- **Tests:** `pytest tests/test_dashboard_index_upload.py -m "not slow" -v` — 2 passed.
- **Also:** `pytest tests/test_stress_lab.py::test_read_index_csv_accepts_getvalue_and_rejects_non_numeric -m "not slow" -v` — passed after aligning on `load_index_returns_from_upload`.
- **Black:** `black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' .` — passed on changed files.
- **Deliberate-break:** patched `dashboard/utils.py` `load_index_returns_from_upload` to use first numeric column → `test_stress_lab_and_grid_prefer_monthly_tr_column` **FAILED** (expected `[0.01, 0.005]`, got `[0.99, 0.88]`) → reverted via `git checkout -- dashboard/utils.py`.
- **Task reconciliation:** All 8/8 checkboxes verified in `cursor-prompt-2666.md`; Stress Lab, Grid, and Wizard use `load_index_returns_from_upload` from `dashboard/utils.py`.