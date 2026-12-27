## Verification (#2678)

### Tests (restored implementation)

```bash
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' dashboard/pages/4_Results.py tests/test_dashboard_results_previous_run.py
pytest tests/test_dashboard_results_previous_run.py::test_earlier_runs_in_the_same_minute_stay_selectable \
  tests/test_dashboard_results_previous_run.py::test_render_compare_with_selector_shows_unique_labels_for_same_minute_runs \
  tests/test_dashboard_results_previous_run.py::test_earlier_run_labels_already_unique_stay_unchanged \
  -m "not slow" -q
```

Result: **3 passed**

### Deliberate break

Temporarily changed `_discover_earlier_run_options` to `return options` (skip `_earlier_run_options_with_unique_labels`).

```bash
pytest tests/test_dashboard_results_previous_run.py::test_earlier_runs_in_the_same_minute_stay_selectable -m "not slow" -q
```

Result: **failed** (`assert len(set(minute_labels.values())) == 2` — duplicate minute-precision labels). Uniquify call restored; test passes again.

### Task reconciliation

All eight task checkboxes checked in `cursor-prompt-2679.md` after `a5f84052` moved uniquify into discovery and this run aligned the acceptance test with that path.