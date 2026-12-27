# Keepalive — issue #2673 acceptance (PR branch `cursor/issue-2673`)

## Task reconciliation (2026-12-27)

Previous iteration added `test_issue_2673_regression_passes_on_origin_main_checker_when_fixed` and updated `agents/cursor-2673.md` without checking off the final PR tasks. Reconciled after verifying `acceptance_2673` locally.

**Progress:** 8/8 tasks complete (acceptance via closing-comment alternate; merge to `main` still open).

## Disposition

Finding **reproduces** on `origin/main` (`If we have upload_time from uv.lock, use it`). Branch **fixes** via PyPI-first check (`Prefer PyPI so lockfile upload-time metadata cannot bypass`).

Closing evidence for issue #2673: `agents/cursor-2673.md` (post when `GITHUB_TOKEN` available).

## Acceptance

- [x] Deliberate-break: regression node fails on pre-fix `63745d0b` and on `origin/main` checker copy; passes on branch.
- [x] Closing-comment alternate: `test_issue_2673_acceptance_via_closing_comment_before_merge` + disposition file.
- [ ] Post-merge: `test_issue_2673_regression_passes_on_origin_main_checker_when_fixed` (skipped until fix lands on `origin/main`).

## Verification commands (this run)

```bash
pytest tests/test_lock_minimum_release_age.py -m "acceptance_2673 and not slow" -v
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_lock_minimum_release_age.py scripts/check_lock_minimum_release_age.py
```

Record results in the commit message for this round.