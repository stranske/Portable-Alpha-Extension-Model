# Issue 2664 — dashboard index upload loader

## Verification (2026-12-25 keepalive)

- **Tests:** `pytest tests/test_dashboard_index_upload.py -m "not slow" -v` — 2 passed.
- **Also:** `pytest tests/test_stress_lab.py::test_read_index_csv_accepts_getvalue_and_rejects_non_numeric -m "not slow" -v` — passed after aligning on `load_index_returns_from_upload`.
- **Black:** `black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' .` — passed on changed files.
- **Deliberate-break:** patched `dashboard/utils.py` `load_index_returns_from_upload` to use first numeric column → `test_stress_lab_and_grid_prefer_monthly_tr_column` **FAILED** (expected `[0.01, 0.005]`, got `[0.99, 0.88]`) → reverted via `git checkout -- dashboard/utils.py`.
- **Task reconciliation:** Implementation verified; Stress Lab and Grid use `load_index_returns_from_upload` from `dashboard/utils.py`; Wizard run path uses the same temp CSV written for `pa_cli` with `load_index_returns(idx_path)` (no duplicate upload temp file).
- **Note:** Keepalive may still show 5/8 until duplicate unchecked tasks in the PR body (outside `auto-status-summary`) are checked—those mirror the three completed implementation tasks.