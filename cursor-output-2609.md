## Keepalive round 2 (2026-12-23)

- PR #2609 body: reconciled `## Tasks` checkboxes, checked deliberate-break, added cross-repo order + gate marker.
- Tests: `pytest tests/test_fact_set_index_returns.py -m "not slow" -q` → 11 passed.
- Deliberate-break: removed `selected.sort` → `test_reads_monthly_returns_in_date_order` failed; reverted.