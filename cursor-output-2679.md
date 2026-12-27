## Verification (#2678)

### Tests (restored implementation)

```bash
pytest tests/test_dashboard_results_previous_run.py::test_earlier_runs_in_the_same_minute_stay_selectable \
  tests/test_dashboard_results_previous_run.py::test_render_compare_with_selector_shows_unique_labels_for_same_minute_runs \
  -m "not slow" -q
```

Result: **2 passed**

### Deliberate break

Temporarily made `_earlier_run_options_with_unique_labels` return `options` unchanged (minute-only labels).

```bash
pytest tests/test_dashboard_results_previous_run.py::test_earlier_runs_in_the_same_minute_stay_selectable -m "not slow" -q
```

Result: **FAILED** — `AssertionError: assert 1 == 2` (duplicate label `2026-01-01 12:00 UTC — shared_output.xlsx`).

Disambiguation restored; named test passes again.