## Verification (keepalive run)

### Tests
```bash
black --check --line-length 100 --exclude '(\.workflows-lib|node_modules)' dashboard/pages/4_Results.py tests/test_dashboard_results_previous_run.py
pytest tests/test_dashboard_results_previous_run.py -m "not slow" -q
pytest tests/test_dashboard_results_previous_run.py::test_earlier_runs_in_the_same_minute_stay_selectable tests/test_dashboard_results_previous_run.py::test_earlier_run_labels_already_unique_stay_unchanged -m "not slow" -q
```

All passed (22 tests in file after adding selectbox wiring test).

### Deliberate break
Temporarily set `_render_compare_with_selector` to use `earlier_options` instead of `_earlier_run_options_with_unique_labels(earlier_options)`, then ran:

```bash
pytest tests/test_dashboard_results_previous_run.py::test_earlier_runs_in_the_same_minute_stay_selectable -m "not slow" -q
```

Result: **FAILED** (`AssertionError` on manifest resolution — duplicate minute-level label mapped to the wrong prior). Restored production code; named test **passed** again.

### PR body
`GITHUB_TOKEN` was empty in this runner; task checkboxes reconciled in `cursor-prompt-2679.md` for the keepalive loop to sync to the PR.