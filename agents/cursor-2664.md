<!-- bootstrap for cursor on issue #2664 run:51802710987-1 -->

## Verification (keepalive)

- **Named test:** `pytest tests/test_dashboard_index_upload.py::test_stress_lab_and_grid_prefer_monthly_tr_column -m "not slow"` — PASS (loads `[0.01, 0.005]` from reproduction CSV on Stress Lab, Scenario Grid, and Wizard).
- **Deliberate-break:** temporarily shadowed `_read_index_csv` in `6_Stress_Lab.py` with first-numeric-column logic → `test_stress_lab_and_grid_prefer_monthly_tr_column` FAILED (`[0.99, 0.88]` vs `[0.01, 0.005]`) → reverted via `git checkout` before commit (2026-12-25 keepalive round).
- **Task reconciliation:** implementation tasks 1–3 and duplicate “Additional PR tasks” 1–3 verified in commits `914e2237`–`bca5d67b`; acceptance named test PASS after `load_index_returns_from_bytes` in `dashboard/utils.py`. PR body should check all six implementation checkboxes (additional block duplicates the main tasks).
- **Keepalive (2026-12-25):** `pytest tests/test_dashboard_index_upload.py -m "not slow"` — PASS; Wizard run path uses `load_index_returns(idx_path)` after temp CSV write (aligned with Grid/Stress Lab helper).
- **Task reconciliation (2026-12-25, round 2):** All six implementation checkboxes verified (`load_index_returns_from_upload` / `_read_index_csv` in `dashboard/utils.py`; Stress Lab, Grid, Wizard). `cursor-prompt-2666.md` updated 8/8; PR body checkbox sync deferred to keepalive `autoReconcileTasks` (no `GITHUB_TOKEN` in agent shell).
- **Keepalive (2026-12-25, round 2):** Wizard simulation upload parses via `load_index_returns_from_upload(idx)` while `idx_path` still feeds CLI args. `pytest tests/test_dashboard_index_upload.py -m "not slow"` — PASS; `black --check --line-length 100` on changed Python — PASS.