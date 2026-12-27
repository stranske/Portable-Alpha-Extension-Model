# Keepalive — issue #2673 acceptance (PR #2675, branch `cursor/issue-2673`)

## Task reconciliation (2026-12-27)

Scope tasks on the branch are verified locally; **fix is not merged** until PR #2675 lands on `main`.

**Progress:** branch implements PyPI-first verification + `acceptance_2673` deliberate-break pair; merge-base compare from `origin/main` merged.

## Disposition

The advisory finding **reproduces** on pre-fix `check_lock_minimum_release_age.py` (pinned at `63745d0b`). This branch **fixes** it by preferring PyPI when available and comparing lockfiles from **merge-base** (`resolve_merge_base`).

Closing evidence: `agents/cursor-2673.md` and `tests/test_lock_minimum_release_age.py` (`acceptance_2673`).

## Acceptance (pre-merge)

- [ ] Fix merged to `main` (regression fails on pre-fix `63745d0b`, passes on PR head after merge).

## Deliberate-break (record for PR comment)

| Stage | Command | Result |
|-------|---------|--------|
| Pre-fix checker (`63745d0b`) | `test_issue_2673_regression_fails_on_pre_fix_script` | FAIL regression node |
| `origin/main` checker copy | `test_issue_2673_regression_fails_on_origin_main_checker` | FAIL regression node |
| Fixed branch | `ISSUE_2673_REGRESSION_NODE` | PASS |

## Verification commands (this run)

```bash
pytest tests/test_lock_minimum_release_age.py -m "acceptance_2673 and not slow" -v
pytest tests/test_lock_minimum_release_age.py -m "not slow" -q
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_lock_minimum_release_age.py scripts/check_lock_minimum_release_age.py
```

Results: acceptance_2673 **6 passed**; not-slow suite **70 passed**; black **OK**.