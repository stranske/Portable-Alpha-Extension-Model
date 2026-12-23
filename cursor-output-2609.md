## PR body updates (apply when `gh` token available)

Mark all implementation tasks complete and check the deliberate-break acceptance criterion:

### Additional PR tasks (check all)

- [x] `load_fact_set_index_returns` in `pa_core/data/fact_set_returns.py`
- [x] Export in `pa_core/data/__init__.py`
- [x] CLI `--index-facts` in `pa_core/cli.py`
- [x] `tests/test_fact_set_index_returns.py`

### Acceptance Criteria

- [x] Deliberate-break: removed date sort → `test_reads_monthly_returns_in_date_order` failed → sort restored (keepalive 2609).

Append to PR body (if missing):

```html
<!-- deliberate-break: test=tests/test_fact_set_index_returns.py::test_reads_monthly_returns_in_date_order test-file=tests/test_fact_set_index_returns.py break-file=pa_core/data/fact_set_returns.py -->
```

**Progress:** 12/12 tasks complete when the above checkboxes are applied.