## #2678 keepalive verification

### Tests (restored implementation)

```bash
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' dashboard/pages/4_Results.py tests/test_dashboard_results_previous_run.py
pytest tests/test_dashboard_results_previous_run.py::test_earlier_run_options_with_unique_labels_disambiguates_collisions \
  tests/test_dashboard_results_previous_run.py::test_earlier_runs_in_the_same_minute_stay_selectable \
  tests/test_dashboard_results_previous_run.py::test_render_compare_with_selector_shows_unique_labels_for_same_minute_runs \
  tests/test_dashboard_results_previous_run.py::test_earlier_run_labels_already_unique_stay_unchanged \
  -m "not slow" -q
```

### Deliberate break

Temporarily changed `_discover_earlier_run_options` to `return options` (skip `_earlier_run_options_with_unique_labels`).

```bash
pytest tests/test_dashboard_results_previous_run.py::test_earlier_runs_in_the_same_minute_stay_selectable -m "not slow" -q
```

Result: **failed** (`assert len(set(minute_labels.values())) == 2` — duplicate `2026-01-01 12:00 UTC — shared_output.xlsx`). Uniquify restored; named test passes again.

### Task reconciliation

All eight task checkboxes checked in `cursor-prompt-2679.md` after verification (implementation in `a5f84052`, acceptance tests, deliberate break, and direct `_earlier_run_options_with_unique_labels` unit test).