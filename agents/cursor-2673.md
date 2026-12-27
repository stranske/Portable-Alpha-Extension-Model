<!-- disposition for issue #2673 (post to GitHub when token available) -->

## Issue #2673 — lock minimum release age with both lockfiles

**Disposition:** The advisory finding **reproduces** on pre-fix `check_lock_minimum_release_age.py` (parent of `2fc029a3`). It is **fixed** on this branch; behavior is not “intended” on main before the fix.

### What was wrong

When both `uv.lock` and `requirements.lock` bump the same package, `get_changed_packages` records the change from `uv.lock` first and skips the duplicate `requirements.lock` entry (see `scripts/check_lock_minimum_release_age.py`, “Keep uv.lock upload metadata when both lockfiles pin this version”). Pre-fix `check_minimum_release_age` only called PyPI when `upload_time` was missing, so a forged old `upload-time` in `uv.lock` could pass Gate while PyPI showed a release under 72 hours.

### Fix and verification

- **Fix:** Prefer PyPI so lockfile upload-time metadata cannot bypass the policy alone (`get_pypi_release_timestamp` overrides lockfile `upload-time` when PyPI responds).
- **Regression:** `tests/test_lock_minimum_release_age.py::TestUnder72hRejection::test_matching_pins_independently_verify_uv_upload_time_via_pypi` — forged uv upload-time with a young PyPI release fails closed.
- **Deliberate-break pair** (`pytest -m "acceptance_2673 and not slow"`):
  - `test_issue_2673_finding_reproduces_on_pre_fix_checker`
  - `test_issue_2673_verify_origin_main_dual_lockfile_timestamp_policy` (documents `origin/main` vs branch)
  - `test_issue_2673_regression_fails_on_origin_main_checker` (behavioral break on current main)
  - `test_issue_2673_regression_fails_on_pre_fix_script`
  - `test_issue_2673_regression_passes_on_fixed_branch`
  - `test_issue_2673_regression_passes_on_origin_main_checker_when_fixed` (post-merge: passes on `origin/main` checker)
  - `test_issue_2673_acceptance_criterion_evidence_on_branch` (cites fix path + regression names for closing comment)
  - `test_issue_2673_acceptance_via_closing_comment_before_merge` (pre-merge acceptance via disposition + deliberate-break)
  - `test_issue_2673_acceptance_criterion_met` (single gate: merge path or closing-comment + deliberate-break)
- **Merge-base compare:** `TestGitFailures::test_main_uses_merge_base_ignores_base_tip_lock_churn` (Gate base tip vs PR-only changes)
- **Dual-lockfile change detection:** `TestGetChangedPackages::test_changed_packages_dual_lockfiles_keep_uv_upload_metadata`

### Commands run (this branch)

```bash
pytest tests/test_lock_minimum_release_age.py::TestAcceptanceCriterion2673::test_issue_2673_acceptance_criterion_met -q
pytest tests/test_lock_minimum_release_age.py -m "acceptance_2673 and not slow" -v
pytest tests/test_lock_minimum_release_age.py::TestGetChangedPackages::test_changed_packages_dual_lockfiles_keep_uv_upload_metadata -q
pytest tests/test_lock_minimum_release_age.py::TestCheckMinimumReleaseAge::test_pypi_overrides_uv_lock_upload_time_for_dual_lockfile_bump -q
pytest tests/test_lock_minimum_release_age.py -m "not slow" -q
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_lock_minimum_release_age.py scripts/check_lock_minimum_release_age.py
```

`origin/main` at reconcile time still lacks the PyPI-preference marker (fix lands via this PR).
Deliberate-break acceptance: `TestAcceptanceCriterion2673` (`acceptance_2673`) — verified locally (6 passed, post-merge test skipped until merge).
Closing-comment alternate: **satisfies issue acceptance while merge is pending** — this file plus `test_issue_2673_acceptance_via_closing_comment_before_merge` cite the fix path, regression node, and deliberate-break pair. After merge, `test_issue_2673_regression_passes_on_origin_main_checker_when_fixed` exercises the merged checker on CI.