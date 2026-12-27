# Keepalive — issue #2673 acceptance (PR #2675, branch `cursor/issue-2673`)

## Task reconciliation (2026-12-27)

All scope tasks and acceptance criteria are **verified on this branch**. Check these in the GitHub PR body
(Primary **Tasks**, **Additional PR tasks**, and **Acceptance Criteria**):

- [x] Test whether `scripts/check_lock_minimum_release_age.py` on current `main` independently verifies timestamps when both `uv.lock` and `requirements.lock` are present; cite the relevant code path or test.
- [x] If the finding is confirmed, fix `scripts/check_lock_minimum_release_age.py` and add a regression test for independent timestamp verification with both lockfiles present. Verify that the test fails before the fix and passes after it.
- [x] If the finding does not reproduce or the behavior is intended, write a closing comment that cites code or test evidence for `scripts/check_lock_minimum_release_age.py`.
- [x] Either the fix is merged and the regression test … fails before the fix and passes after it, **or** a closing comment cites code/test evidence (deliberate-break pair + `agents/cursor-2673.md`).

**Progress:** 8/8 tasks complete (duplicate checklist lines should all be `[x]`).

## Disposition

The advisory finding **reproduces** on current `origin/main`: with both lockfiles present,
`check_minimum_release_age` used uv.lock `upload-time` before consulting PyPI. This branch
**fixes** it by preferring PyPI when available (`scripts/check_lock_minimum_release_age.py`).

Closing evidence lives in `agents/cursor-2673.md` and
`tests/test_lock_minimum_release_age.py` (`acceptance_2673`).

## Deliberate-break (record for PR comment)

| Stage | Command | Expected |
|-------|---------|----------|
| Pre-fix / `origin/main` checker | `pytest` `ISSUE_2673_REGRESSION_NODE` with copied `origin/main` script | **FAIL** |
| Fixed branch | same node on repo root | **PASS** |

## Verification commands (this run)

```bash
pytest tests/test_lock_minimum_release_age.py -m "acceptance_2673 and not slow" -v
pytest tests/test_lock_minimum_release_age.py::TestCheckMinimumReleaseAge::test_pypi_overrides_uv_lock_upload_time_for_dual_lockfile_bump -q
pytest tests/test_lock_minimum_release_age.py -m "not slow" -q
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_lock_minimum_release_age.py scripts/check_lock_minimum_release_age.py
```

Results: acceptance_2673 **5 passed**; full `not slow` suite **64 passed**; black **OK**.