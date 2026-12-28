## Issue #2685 / PR #2686 — keepalive reconciliation

- Reconciled duplicate task checkboxes in `cursor-prompt-2686.md` and `pr-2686-body.md` after commits `98f47300` and `297cfb34`.
- Ran acceptance CLI: `check_docs_drift.py --only scripts/emit_reference_run.sh` → `drift: 0`.
- Ran informational `docs_drift_fix_agent.py` (no `--apply`) → `finding_count: 0` for interoperability-standards only.
- Added `test_issue_2685_docs_drift_scripts_compile` to lock `py_compile` acceptance in pytest.

**Tests:** `pytest tests/test_check_docs_drift_issue_2685.py -m "not slow" -q`

**Note:** `gh pr edit` unavailable in this runner (no `GH_TOKEN`); use `pr-2686-body.md` as the PR body mirror.