# Keepalive — issue #2673 acceptance (PR #2675, branch `cursor/issue-2673`)

## Task reconciliation (2026-12-27)

All scope tasks and acceptance criteria are **verified on this branch**. Checkboxes updated in PR #2675 (status summary + full issue tasks/acceptance).

**Progress:** 8/8 actionable checkboxes complete (status summary tasks + acceptance; full-issue duplicates).

## Disposition

The advisory finding **reproduces** on pre-fix `check_lock_minimum_release_age.py`. This branch **fixes** it by preferring PyPI when available and comparing lockfiles from **merge-base** (`resolve_merge_base`).

Closing evidence: `agents/cursor-2673.md` and `tests/test_lock_minimum_release_age.py` (`acceptance_2673`).

## Deliberate-break (record for PR comment)

| Stage | Command | Result |
|-------|---------|--------|
| Pre-fix checker | `test_issue_2673_regression_fails_on_pre_fix_script` | FAIL regression node |
| `origin/main` checker copy | `test_issue_2673_regression_fails_on_origin_main_checker` | FAIL regression node |
| Fixed branch | `ISSUE_2673_REGRESSION_NODE` | PASS |

## Verification commands (this run)

```bash
pytest tests/test_lock_minimum_release_age.py -m "acceptance_2673 and not slow" -v
pytest tests/test_lock_minimum_release_age.py::TestAcceptanceCriterion2673::test_issue_2673_acceptance_criterion_evidence_on_branch -q
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_lock_minimum_release_age.py
```

Results: acceptance_2673 **6 passed**; acceptance evidence test **1 passed**; black **OK**.