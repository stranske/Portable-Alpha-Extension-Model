# Keepalive — issue #2673 acceptance (PR branch `cursor/issue-2673`)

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
pytest tests/test_lock_minimum_release_age.py -m "not slow" -q
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' tests/test_lock_minimum_release_age.py
ruff check tests/test_lock_minimum_release_age.py
```

All of the above passed in this workspace.