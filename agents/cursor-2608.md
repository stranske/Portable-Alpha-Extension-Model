<!-- bootstrap for cursor on issue #2608 run:51290258185-1 -->

## Cross-repo order

1. **Land first:** `stranske/Portable-Alpha-Extension-Model` (this PR). Delivers `pa_core.data.load_fact_set_index_returns` and CLI `--index-facts` for `fact-set/v1` monthly `perf.period_return` index series.
2. **Pin after merge:** `stranske/Deliverable-Render` ([issue #228](https://github.com/stranske/Deliverable-Render/issues/228)) should pin this repo at the merge commit SHA (or released revision) before enabling canary paths that ingest PAEM index facts.
3. **Follow-up on Deliverable-Render:** Wire index input from `fact-set/v1` (same ontology/unit/frequency constraints) using the sealed PAEM reader contract; do not merge DR consumer changes until this PR is on `main` and canary is green (barrier: source sealed → canary → remainder).

## Verification (2026-12-23, keepalive run 2609, round 2)

**Suite:** `pytest tests/test_fact_set_index_returns.py -m "not slow" -q` → 11 passed.

**Deliberate-break (manual):** Removed `selected.sort(key=lambda row: row[0])` in `pa_core/data/fact_set_returns.py`, then:

`pytest tests/test_fact_set_index_returns.py::test_reads_monthly_returns_in_date_order -m "not slow" -q` → **FAILED** (values `[0.03, 0.01, 0.02]` vs expected `[0.01, 0.02, 0.03]`; zip index/`fact_refs` also wrong). Sort restored; full suite green again.

**PR #2609:** Reconciled duplicate `## Tasks` checkboxes, checked deliberate-break acceptance, added cross-repo order + deliberate-break marker in body.

**Task reconciliation:** Implementation tasks under “Additional PR tasks” duplicate the main checklist (already implemented); mark those `[x]` together with the deliberate-break acceptance line.

**PR body marker (for `scripts/check_deliberate_break.py`):**

```html
<!-- deliberate-break: test=tests/test_fact_set_index_returns.py::test_reads_monthly_returns_in_date_order test-file=tests/test_fact_set_index_returns.py break-file=pa_core/data/fact_set_returns.py -->
```