## #2685 / PR #2686 — docs drift batch `docs-drift-01`

### Repaired finding (PR body evidence)

**Finding:** `docs/contracts/interoperability-standards.md` → `` `scripts/emit_reference_run.sh` `` (`dangling_reference`); marker `<!-- docs-drift-finding:032517dde428af88 -->`.

| | |
| --- | --- |
| **Before** | The synced conformance job looks for `` `scripts/emit_reference_run.sh` `` today; that name stays valid as a one-line wrapper for CI. |
| **After** | The synced conformance job (``.github/workflows/backplane-conformance.yml``) invokes an executable `scripts/emit_reference_run.sh` when present; that conventional name stays valid as a one-line wrapper for CI. |
| **Source** | No `scripts/emit_reference_run.sh` in tree; `.github/workflows/backplane-conformance.yml` lines 77–80 use `[ -x ./scripts/emit_reference_run.sh ]` then run or skip. |

Full text also in `agents/cursor-2685.md`. Canonical merged PR body draft: `pr-2686-body.md` (apply with `gh pr edit 2686 --body-file pr-2686-body.md` when `GH_TOKEN` is available).

### Checks

```bash
python3 scripts/check_docs_drift.py --json --docs docs/contracts/interoperability-standards.md --only scripts/emit_reference_run.sh
# {"summary": {"drift": 0, "by_type": {}}, "drift": []}

python3 -m py_compile scripts/check_docs_drift.py scripts/docs_drift_fix_agent.py

python3 scripts/docs_drift_fix_agent.py --repo-root . --json --docs docs/contracts/interoperability-standards.md
# finding_count: 0
```

### Docs-only batch

Repair commit touches only `docs/contracts/interoperability-standards.md`; keepalive artifacts are `*.md` only.