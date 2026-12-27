# Keepalive — issue #2673 acceptance (branch `cursor/issue-2673`)

## Status (2026-12-27)

**Acceptance:** satisfied via **closing-comment alternate** (fix not yet on `origin/main`; deliberate-break verified).

## Evidence

- **Fix path:** `scripts/check_lock_minimum_release_age.py` — PyPI preferred over uv.lock `upload-time` (`Prefer PyPI so lockfile upload-time metadata cannot bypass`).
- **Regression:** `test_matching_pins_independently_verify_uv_upload_time_via_pypi`.
- **Deliberate-break pair:** `test_issue_2673_regression_fails_on_pre_fix_script`, `test_issue_2673_regression_fails_on_origin_main_checker`; passes on `test_issue_2673_regression_passes_on_fixed_branch`.
- **Closing disposition:** `agents/cursor-2673.md` (post to GitHub when token available); enforced by `test_issue_2673_acceptance_via_closing_comment_before_merge`.

## Commands (this run)

```bash
pytest tests/test_lock_minimum_release_age.py -m "acceptance_2673 and not slow" -q
# 7 passed, 1 skipped (post-merge test until PyPI preference lands on main)
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' scripts/check_lock_minimum_release_age.py tests/test_lock_minimum_release_age.py
```

**Post-merge:** re-run acceptance after merge; `test_issue_2673_regression_passes_on_origin_main_checker_when_fixed` should run instead of skip.