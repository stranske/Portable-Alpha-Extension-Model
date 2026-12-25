# Product contract — stranske/Portable-Alpha-Extension-Model
_First draft generated 2026-09-20 from the audit scorecard; the repo owns this file from now on. A PR that adds a user-facing route, command or page adds a line here. The audit's Phase 1.5 scores every line below and prints any surface not listed as UNSCORED._

## Purpose
Allocate capital across portable-alpha sleeves, simulate returns and financing, and report risk/return results, sweeps and exports.

## Primary journey
Provide config and index → run simulation → inspect sleeve metrics → sweep parameters → export Excel, PNG or board pack.

## Core functions
| id | a user can … and sees … | entry point | probe (how to exercise it; vary these determinants) | status 2026-09-20 |
|---|---|---|---|---|
| F1 | an analyst can run the model and sees per-sleeve return and risk metrics plus run artifacts | `run_single(config, index_series)` (library); CLI `pa run --config <cfg> --index <idx>` reaches `run_single` only when the config's `analysis_mode` is not a sweep mode or `--sensitivity` is passed, otherwise it dispatches to the sweep | vary `theta_extpa` 0.2/0.8; compare metrics and returned artifacts | PARTIAL |
| F2 | an analyst can run a sweep and sees grid-point summaries and Excel charts | CLI or sweep library/orchestrator | run `alpha_shares` sweep; compare 187 points and ExternalPA returns; test CLI export | PARTIAL |
| F3 | an analyst can export results and sees Excel, PNG or board-pack files | `pa run --config <cfg> --index <idx> --png` and, separately, `pa run --config <cfg> --index <idx> --packet` (`--config` is required; `--index` is required unless `--validate-only`) | run each export command on its own under Plotly 7; inspect the produced artifacts and the image-export failure for each | PARTIAL |
| F4 | an analyst can use the Scenario Wizard and sees the configured run on the Results page | Streamlit `pages/3_Scenario_Wizard.py` → `pages/4_Results.py` | `pytest tests/test_wizard_run_journey_apptest.py::test_index_uploader_survives_rerun_after_run_click` | EXERCISED |
| F5 | an analyst can run the Scenario Grid and sees in-page grid and frontier results | Streamlit `pages/5_Scenario_Grid.py` (independent of the wizard) | vary the grid ranges; compare the in-page results | NOT-EXERCISED |
| F6 | an analyst can apply a Stress Lab preset and sees in-page stressed results | Streamlit `pages/6_Stress_Lab.py` (independent of the wizard) | vary the preset; compare the in-page results | NOT-EXERCISED |

## Known gaps at draft time
- F1: API metrics respond to theta; Plotly 7 image export is caught and CLI continues without requested image (issue #2287).
- F2: library sweep varies for `alpha_shares`; the CLI sweep aborts in `export_sweep_results` on the Plotly 7 `engine` TypeError before writing its manifest (#2287), so the sweep export path fails rather than completing without an image. `monthly_returns` scales financing by `beta_share` and alpha by `alpha_share`; InternalPA has `beta_share` zero (#2280 fixed).
- F3: no public summary-CSV API exists; CLI image-export failure is caught and omits PNG/PDF (issue #2287).

## Dashboard routes (current inventory 2026-12-12)

| # | route | page module | witness (offline tests) |
|---|---|---|---|
| 1 | Asset Library | `dashboard/pages/1_Asset_Library.py` | `tests/test_dashboard_sample_paths.py` |
| 2 | Portfolio Builder | `dashboard/pages/2_Portfolio_Builder.py` | `tests/test_portfolio_builder_page.py` |
| 3 | Scenario Wizard | `dashboard/pages/3_Scenario_Wizard.py` | `tests/test_wizard_run_journey_apptest.py` |
| 4 | Results | `dashboard/pages/4_Results.py` | `tests/test_wizard_run_journey_apptest.py`, `tests/test_dashboard_explain_results.py`, `tests/test_dashboard_comparison_llm.py` |
| 5 | Scenario Grid | `dashboard/pages/5_Scenario_Grid.py` | `tests/test_scenario_grid.py` |
| 6 | Stress Lab | `dashboard/pages/6_Stress_Lab.py` | `tests/test_stress_lab.py` |
| 7 | Run Logs | `dashboard/pages/7_Run_Logs.py` | `tests/test_dashboard_run_logs_page.py` |

## LLM panels (current inventory 2026-12-12)

Install, env vars, and offline checks: `docs/llm_features.md`.

| panel | host page | witness (offline tests) |
|---|---|---|
| Explain Results | `dashboard/pages/4_Results.py` | `tests/test_dashboard_explain_results.py`, `tests/test_result_explain.py` |
| LLM Comparison | `dashboard/pages/4_Results.py` | `tests/test_dashboard_comparison_llm.py`, `tests/test_llm_compare_runs.py` |
| Wizard Config Chat | `dashboard/pages/3_Scenario_Wizard.py` | `tests/test_wizard_config_chat_flow.py`, `tests/test_dashboard_config_chat.py` |

## Core-function evidence (current, 2026-12-12)

The historical scorecard table above is unchanged (`status 2026-09-20`). This section records the current witness tests and disposition without rewriting that row.

| id | current scope | witness (pytest) | disposition 2026-12-12 |
|---|---|---|---|
| F1 | library/CLI single run; metrics vary with `theta_extpa` | `tests/test_cli.py` and metrics tests exercising `run_single` | PARTIAL (unchanged from audit) |
| F2 | library `alpha_shares` sweep; CLI sweep export | `tests/test_sweep_config.py`, `tests/test_cli_sweep_png_export.py` | PARTIAL; sweep export exercised under the supported Plotly 6.x pin |
| F3 | Excel, PNG, and board-pack CLI exports | `tests/test_export_backend.py`, `tests/test_cli.py`, `tests/test_cli_packet_diff.py` | PARTIAL; exports exercised under `plotly>=6.7.0,<7`, not Plotly 7 |
| F4 | Scenario Wizard → Results journey | `tests/test_wizard_run_journey_apptest.py::test_index_uploader_survives_rerun_after_run_click` | EXERCISED |
| F5 | Scenario Grid sweep, frontier, and promotion | `tests/test_scenario_grid.py` (e.g. `test_main_runs_cached_sweep_and_promotes_clicked_selection`, `test_funded_grid_totals_and_config_roundtrip`) | EXERCISED; grid range and capital inputs vary with compared in-page results |
| F6 | Stress Lab sample/upload/session run flow and preset sensitivity | `tests/test_stress_lab.py` (`test_stress_lab_main_*`, `test_stress_lab_preset_changes_displayed_metrics`) | EXERCISED; `test_stress_lab_preset_changes_displayed_metrics` varies preset without stubbing `apply_stress_preset` and compares stressed summaries and delta downloads |

### Stress Lab preset sensitivity (witnessed 2026-12-25)

`test_stress_lab_preset_changes_displayed_metrics` drives Stress Lab `main()` with distinct presets, uses the real preset applier, and asserts in-page stressed summaries and delta CSV payloads differ across presets. `test_stress_lab_main_*` tests also call the real preset applier (orchestrator and reporting remain stubbed for deterministic wiring checks).

## Plotly image export (sources)

| observation date | source | statement |
|---|---|---|
| 2026-09-20 | audit scorecard; issue #2287 | Plotly 7 `engine` TypeError broke sweep export and caught CLI PNG export (see **Known gaps at draft time**). |
| 2026-12-12 | `pyproject.toml`; `tests/test_export_backend.py::test_plotly_dependency_excludes_unverified_major` | Supported range is `plotly>=6.7.0,<7` with Kaleido static export; Plotly 7 remains out of scope until the export stack is verified. |
