## Issue #2685 — keepalive round (docs-drift batch)

### Finding tied to doc edit

- **`docs-drift-finding:032517dde428af88`** — `dangling_reference` → `scripts/emit_reference_run.sh`
- **Commit:** `803ea343` — F1 only; workflow cited in backticks; script path in plain prose.

### Verification (exit 0)

```bash
python3 scripts/check_docs_drift.py --json --docs docs/contracts/interoperability-standards.md --only scripts/emit_reference_run.sh
python3 -m py_compile scripts/check_docs_drift.py scripts/docs_drift_fix_agent.py
python3 scripts/docs_drift_fix_agent.py --repo-root . --json --docs docs/contracts/interoperability-standards.md
python3 scripts/docs_drift_fix_agent.py --repo-root . --docs docs/contracts/interoperability-standards.md
pytest tests/test_check_docs_drift_issue_2685.py -m "not slow" -q
```

- `docs_drift_fix_agent` JSON: `finding_count: 0` (no remaining batch findings).
- Regression tests: `tests/test_check_docs_drift_issue_2685.py` (bounded acceptance CLI, fix-agent `finding_count: 0`, deliberate-break unit cases).

### PR body / before-after

See `pr-2686-body.md` and `agents/cursor-2685.md` for before/after claims and verification sources.