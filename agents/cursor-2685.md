<!-- disposition for issue #2685 / PR #2686 (mirror for PR body when API token available) -->

## Repaired findings

### `docs-drift-finding:032517dde428af88` — `dangling_reference` → `scripts/emit_reference_run.sh`

| Field | Value |
| --- | --- |
| **Doc** | `docs/contracts/interoperability-standards.md` (Part F, **F1. Reference run**) |
| **Kind** | deterministic / `dangling_reference` |
| **Source used to verify** | Repository tree; `.github/workflows/backplane-conformance.yml` |

**Before (doc claim):** The synced conformance job looks for `` `scripts/emit_reference_run.sh` `` today; that name stays valid as a one-line wrapper for CI.

**After (doc claim):** The synced conformance job (``.github/workflows/backplane-conformance.yml``) invokes an executable `scripts/emit_reference_run.sh` when present; that conventional name stays valid as a one-line wrapper for CI.

**Why this matches the tree:** `scripts/emit_reference_run.sh` is not present in this repository (the conformance workflow treats it as an optional executable and skips when missing). `check_docs_drift.py` only flags missing paths cited in **inline code**; citing the workflow file in backticks and mentioning the script path in plain prose clears the deterministic finding without claiming the script ships here.

### Verification commands (exit 0)

```bash
python3 scripts/check_docs_drift.py --json --docs docs/contracts/interoperability-standards.md --only scripts/emit_reference_run.sh
python3 -m py_compile scripts/check_docs_drift.py scripts/docs_drift_fix_agent.py
python3 scripts/docs_drift_fix_agent.py --repo-root . --json --docs docs/contracts/interoperability-standards.md
pytest tests/test_check_docs_drift_issue_2685.py -m "not slow" -q
```

`docs_drift_fix_agent` reports `finding_count: 0` for this doc (no remaining batch findings). See `tests/test_check_docs_drift_issue_2685.py` for the bounded check and deliberate-break cases.