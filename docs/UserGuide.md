# Portable Alpha-Extension Model User Guide

This program simulates a portable‑alpha plus active‑extension strategy. Each run
distributes capital across internal, external portable‑alpha and active‑extension
sleeves and draws joint return paths. The command line prints a summary and
writes an Excel workbook with an embedded risk‑return chart along with optional
additional figures. Use ``pa run`` to access all command‑line
features—including dashboard launch and static exports. The parameter templates
in `config/` already include the mandatory `ShortfallProb` risk metric so the
CLI will fail fast if you remove it. All tutorials assume you invoke the program
via ``pa run``. All parameter files include an `analysis_mode`
field selecting `returns`, `capital`, `alpha_shares` or `vol_mult`. The CLI
validates this value.

The model is designed to help you explore three core ideas:

* **Risk/return trade‑offs** – how annualised return compares with volatility.
* **Funding shortfall probability** – share of paths where the terminal compounded return falls below the annualised threshold.
* **Tracking error** – annualised volatility of active returns versus the benchmark.

The introductory tutorials demonstrate how to implement a run, interpret these metrics and visualise them so you can test each idea in a repeatable workflow.

### Quick start

#### ModelConfig vs Scenario

The project uses two YAML schemas:

- `ModelConfig` (`pa_core/config.py`) captures simulation settings such as run length,
  capital allocation, and risk metrics. Use it with the CLI (`--config`) and for
  parameter sweeps.
- `Scenario` (`pa_core/schema.py`) captures market data: index/asset returns,
  correlations, portfolios, and sleeve definitions. Use it with `pa validate --schema scenario`
  or when building scenario grids/portfolios.

Each run pairs exactly one `ModelConfig` with one `Scenario`. They are intentionally
separate: `ModelConfig` focuses on run-level assumptions and sweep ranges, while
`Scenario` focuses on market inputs and portfolio structure. Use `ModelConfig`
when you are tuning simulation length, financing, or sweep parameters; use
`Scenario` when you are changing the asset universe, correlations, or sleeve mix.

1. **Create and validate a scenario** – draft a YAML configuration and verify the schema with `pa validate`. A minimal example is provided in `templates/scenario_example.yaml`:

   > **Scenario structure:**
   > A scenario YAML file must include the market data inputs:
   > - `index` with `id`, `mu`, and `sigma`.
   > - `assets` (can be empty) plus a complete `correlations` matrix. Asset ids must exclude the index id.
   > - `correlations` must include one pair per unique index/asset combination; missing, duplicate, or extra pairs are rejected.
   > - `portfolios` that reference the defined assets.
   > - Optional `sleeves` that allocate capital shares across alpha sources.
   >
   > Simulation settings such as `analysis_mode` and `risk_metrics` live in `ModelConfig`,
   > not in `Scenario`. For a full list of fields and their descriptions, see the comments in
   > `templates/scenario_example.yaml` or refer to the [Scenario Configuration Guide](docs/ScenarioConfig.md) if available.

   **Index vs assets**
   - `index.id` represents the benchmark series; it must be unique and must not appear in `assets`.
   - Scenario validation raises `ValueError` with the message `Assets must not include index.id` if any asset uses the index id.
   - `CalibrationResult.to_scenario()` always builds `Scenario.assets` from the calibrated series excluding `index_id`, regardless of series ordering.

   Example (invalid because the asset id matches `index.id`):

   ```yaml
   index:
     id: IDX
     mu: 0.05
     sigma: 0.10
   assets:
     - id: IDX
       mu: 0.04
       sigma: 0.08
   ```

   Example (calibration output only keeps non-index assets):

   ```python
   result = calibrate_returns(df, index_id="IDX", annualize=False)
   scenario = result.to_scenario()
   # scenario.index.id == "IDX"
   # scenario.assets contain only non-index series ids
   ```
   ```bash
   pa validate templates/scenario_example.yaml
   ```

2. **Run the simulation** – execute the model with a YAML config (convert legacy CSV files with `pa-convert-params`).
3. **Interpret the metrics** – review the summary table and check `ShortfallProb` and `TE`.
4. **Visualise the results** – launch the dashboard or use `scripts/visualise.py`.

Example quick run:

```bash
# Install dependencies once
pip install -r requirements.txt
pip install -e .
pip install streamlit>=1.35  # required for the dashboard

# Run a quick single-scenario simulation (returns mode by default)
pa run \
  --config config/params_template.yml \
  --index data/sp500tr_fred_divyield.csv \
  --output QuickStart.xlsx
```

To run a multi-scenario sweep, create a YAML file with your sweep parameters
and specify the appropriate mode:

```bash
# Create a capital sweep config (copy and modify params_template.yml)
# Set analysis_mode: capital and add ranges for external_pa_capital, active_ext_capital

pa run \
  --config my_capital_sweep.yml \
  --mode capital \
  --index data/sp500tr_fred_divyield.csv \
  --output CapitalSweep.xlsx
```
The resulting workbook aggregates every scenario on a **Summary** sheet for
easy filtering and dashboard visualisation.

### Key concepts

* **Risk/return trade‑off** – compare annualised return and volatility across sleeves.
* **Funding shortfall risk** – monitor the required `ShortfallProb` metric (include it under `risk_metrics` or configuration fails). It reports the share of paths whose terminal compounded return falls below the annualised threshold over the full horizon.
* **Tracking error** – the annualised standard deviation of active returns versus the benchmark.
* **Max drawdown** – worst peak‑to‑trough decline of the compounded wealth path.
* **Compounded return below zero fraction (Time under water)** – fraction of periods where the cumulative compounded return is below zero.
* **Visualisation** – explore results via the dashboard or scripts.
* **Scenario testing** – alter capital weights or alpha assumptions to see the impact on all metrics.

## 1. Overview

The model allocates capital across three sleeves—internal, external portable‑alpha
and active‑extension—and simulates monthly returns for each. Key outputs include
annualised return, volatility, Value at Risk, tracking error and the required
**ShortfallProb** metric. The tutorials below walk through running a simulation,
interpreting these metrics and visualising them so you can test the model’s main
ideas in practice. Each tutorial highlights how to implement a run, review the
headline metrics and visualise the results so you can evaluate risk/return,
shortfall probability and tracking error in a repeatable workflow.

## 2. Getting Started

1. Run `./setup.sh` once to create a virtual environment and install all dependencies.
2. The script installs **Streamlit** for the dashboard and **Kaleido** for static exports so no extra packages are required.
3. Copy `config/params_template.yml` and edit the values to suit your scenario. Legacy CSV files can be converted with `pa-convert-params`. Launch the CLI with `--config` and supply your index returns via `--index`.
4. **Review defaults** – core correlations and volatilities are locked in `pa_core/config.py` (e.g. `rho_E_M` defaults to `0.0`). Override them in your parameter file only when testing different assumptions.
5. Set the **Analysis mode** in your parameter file to `returns`, `capital`, `alpha_shares` or `vol_mult`. The templates default to `returns`.
6. The index CSV must contain a `Date` column and a monthly total return column. The loader prefers `Monthly_TR`, then `Return`; otherwise it uses the second column and emits a warning.

### Index Data Frequency

The simulation engine expects **monthly** return data. The CLI automatically detects the frequency of your index data and validates it:

- **Monthly data**: Passes validation and runs normally.
- **Daily/Weekly data**: Validation fails by default. Use `--resample monthly` to automatically compound returns to monthly frequency.
- **Quarterly data**: Not directly supported; convert to monthly externally or use finer-grained source data.

Example with resampling:
```bash
pa run \
  --config config/params_template.yml \
  --index daily_returns.csv \
  --resample monthly \
  --output Results.xlsx
```

Resampling compounds each month's observations. A month with no valid observations (no rows, or only non-numeric values) would compound to a 0% return. By default the run stops and lists those months on stderr. Pass `--allow-zero-filled-months` to keep going with 0% months instead. The run still prints the warning and records the months under `data_quality.resample.zero_filled_months` in `manifest.json`.

If you need to override auto-detection (e.g., for irregular data), use `--index-frequency`:
```bash
pa run --config config.yml --index data.csv --index-frequency monthly
```

7. Make sure your parameter file includes `ShortfallProb` under `risk_metrics`; removing it triggers a validation error.
   Older output files that predate this requirement will still load—both the Excel
   exporter and dashboard insert a `ShortfallProb` column with `0.0` so legacy
   results remain compatible.
8. Add `--seed` for reproducible draws. The CLI only supports the NumPy backend,
   so cupy/GPU acceleration is not available. If you set `backend: cupy` in a
   config file or pass `--backend cupy`, configuration validation fails. Include
   `--log-json` to emit a structured JSONL log under `runs/<timestamp>/run.log`.
   The manifest (`manifest.json`) records the selected backend and the log path
   for traceability.
9. When a seed is supplied the program uses `spawn_agent_rngs` to create
   deterministic random-number generators per sleeve so results are fully
   repeatable. Substream IDs are derived from a stable hash of
   `seed + agent_name` (agent names are sorted first), so reordering sleeves
   or adding new ones will not change existing streams. Keep agent names
   stable; renaming a sleeve changes its RNG stream. Use
   `--legacy-agent-rng` to restore the older order-dependent behavior.
   The output workbook includes `rng_seed` and `substream_ids` in the
   `Metadata` sheet.
10. **Financing spikes** are controlled via `internal_spike_prob`, `ext_pa_spike_prob` and `act_ext_spike_prob`. Set them to `0.0` for a simplified first run.
11. Run `pa run --help` at any time to view all command-line options.
12. Include `--dashboard` to open an interactive Streamlit view after the run completes. Example:
    ```bash
    pa run \
      --config config/params_template.yml \
      --index data/sp500tr_fred_divyield.csv \
      --output QuickStart.xlsx \
      --dashboard
    ```
    The dashboard offers an **Auto‑refresh** checkbox so you can reload results periodically while long simulations run.
13. Install Chrome or Chromium if you plan to use `--png`, `--pdf` or `--pptx`; these exports rely on the browser together with the **kaleido** Python package (`pip install kaleido`).

```bash
pa run --config config/params_template.yml --index data/sp500tr_fred_divyield.csv
```
The run prints a console summary and writes an Excel workbook (`Outputs.xlsx` by default). If you include the `--pivot` flag the raw return paths are also saved in an
`AllReturns` sheet. The existing sheet order is retained for compatibility. Convert the extra sheet to an `Outputs.parquet` file and keep it alongside the Excel workbook whenever you want the dashboard to display path‑based charts.

### Configuration template quick reference

The primary configuration file is `config/params_template.yml`. Copy and modify
it to create sweep configurations for different analysis modes. Replace the index
file with your own returns series and set `--output` to avoid overwriting previous runs.

| Scenario type               | Base template                    | Example command |
|-----------------------------|----------------------------------|-----------------|
| Single scenario             | `config/params_template.yml`     | `pa run --config config/params_template.yml --index data/sp500tr_fred_divyield.csv --output MyRun.xlsx` |
| Capital allocation sweep    | Copy `params_template.yml`, set `analysis_mode: capital` | `pa run --config my_capital_sweep.yml --mode capital --index data/sp500tr_fred_divyield.csv --output CapitalSweep.xlsx` |
| Returns sensitivity sweep   | Copy `params_template.yml`, set `analysis_mode: returns` | `pa run --config my_returns_sweep.yml --mode returns --index data/sp500tr_fred_divyield.csv --output ReturnsSweep.xlsx` |
| Alpha shares optimization   | Copy `params_template.yml`, set `analysis_mode: alpha_shares` | `pa run --config my_alpha_sweep.yml --mode alpha_shares --index data/sp500tr_fred_divyield.csv --output AlphaSweep.xlsx` |
| Volatility stress test      | Copy `params_template.yml`, set `analysis_mode: vol_mult` | `pa run --config my_vol_sweep.yml --mode vol_mult --index data/sp500tr_fred_divyield.csv --output VolStressTest.xlsx` |

All four sweep modes run correctly when the appropriate `analysis_mode` and `--mode`
flag are supplied. See the Parameter Sweep Engine section below for YAML snippets.

### CLI flags quick reference (new)

Use these flags to enable committee-ready packets, sensitivity tornado charts, and the constraint-aware sleeve suggestor.

| Flag | Purpose | Default |
|------|---------|---------|
| `--packet` | Generate a PPTX + Excel packet with embedded figures | off |
| `--sensitivity` | Run one-factor sensitivity and include a tornado chart in packet/Excel | off |
| `--suggest-sleeves` | Run constraint-aware sleeve suggestion before simulation | off |
| `--suggest-apply-index` | Auto-apply a suggested row index without prompting | none |
| `--tradeoff-table` | Export a ranked sleeve trade-off table | off |
| `--tradeoff-top` | Top-N rows to include in trade-off table | `10` |
| `--tradeoff-sort` | Column to sort trade-offs by (e.g., `risk_score`) | `risk_score` |
| `--max-te` | Max tracking error constraint for suggestions | `0.02` |
| `--max-breach` | Max breach probability constraint | `0.05` |
| `--max-cvar` | Max CVaR constraint | `0.03` |
| `--sleeve-step` | Capital grid step (in mm) for search | `0.25` |
| `--min-external`/`--max-external` | Bounds for ExternalPA capital (mm) | none |
| `--min-active`/`--max-active` | Bounds for ActiveExt capital (mm) | none |
| `--min-internal`/`--max-internal` | Bounds for InternalPA capital (mm) | none |

Examples:

```bash
# Export full committee packet with sensitivity tornado and attribution visuals
pa run \
   --config my_first_scenario.yml \
   --index data/sp500tr_fred_divyield.csv \
   --output Results.xlsx \
   --packet --sensitivity

# Run sleeve suggestions under risk constraints and export top trade-offs
pa run \
   --config my_first_scenario.yml \
   --index data/sp500tr_fred_divyield.csv \
   --output Results.xlsx \
   --suggest-sleeves \
   --tradeoff-table --tradeoff-top 15 \
   --max-te 0.02 --max-breach 0.05 --max-cvar 0.03 \
   --sleeve-step 0.5
```

### Template details

| Template file | Purpose | Key parameters |
|---------------|---------|----------------|
| `params_template.yml` | Single-scenario YAML baseline | `analysis_mode`, capital amounts, risk metrics |

Create sweep configurations by copying `params_template.yml` and setting the
appropriate `analysis_mode`. See the Parameter Sweep Engine section for the
key parameters used by each mode.
## 3. Introductory Tutorial Series

The following tutorials provide a hands‑on introduction to the model.
Work through them in order to learn how to implement a run, interpret
the key metrics and visualise the results.  This quick start teaches you
how to evaluate the model’s three main purposes—**risk/return trade‑offs**,
**funding shortfall probability** and **tracking error**—in a repeatable
workflow.

### Tutorial roadmap

1. **Introductory Tutorial 1 – Master the Program (5 Parts)**
   - **Part 1**: Basic Program Operation - single scenario fundamentals
   - **Part 2**: Capital Mode - allocation percentage sweeps
   - **Part 3**: Alpha Shares Mode - alpha/beta split optimization
   - **Part 4**: Vol Mult Mode - volatility stress testing
   - **Part 5**: Returns Mode - return/volatility sensitivity analysis
2. **Introductory Tutorial 2 – Interpret the Metrics** – review `AnnReturn`, `AnnVol`, `ShortfallProb` and `TE` in the console and workbook.
3. **Introductory Tutorial 3 – Visualise the Results** – launch the dashboard or notebook to explore the risk‑return scatter, funding fan and return distribution.
   These first three tutorials form a quick‑start sequence for testing the core ideas.
4. **Export Charts** – save PNG, PDF, PPTX, HTML or GIF figures directly from the CLI.
5. **Generate Custom Visualisations** – use `scripts/visualise.py` on saved outputs.
6. **Implement a New Agent** – subclass `BaseAgent` and register it.
7. **Customise Visual Style** – adjust YAML theme files and reload.
8. **Stress-Test Your Assumptions** – run multiple scenarios and compare metrics.
9. **Save Everything with Export Bundles** – archive figures via `viz.export_bundle`.
10. **Explore the Chart Gallery** – open `viz_gallery.ipynb` for a hands-on tour of every plotting helper.

### Parameter Sweep Engine

Use `--mode` to run automated sweeps across common parameters.  The CLI writes a
spreadsheet summarising each combination and embeds a risk‑return chart using
`viz.risk_return.make()` so results align with the single‑run workflow.
All sweep results feed into the same visualisation functions as single runs—
helpers like `risk_return`, `surface` and `fan` therefore work across every
analysis mode without modification.  Parameter ranges are supplied via a YAML or
CSV file so the CLI can iterate through each scenario automatically.

#### Capital mode
- **Purpose:** Test different allocation mixes between the external PA and
  active‑extension sleeves.
- **Key parameters:** Built-in mode grid uses `max_external_combined_pct`,
  `external_step_size_pct`, and `total_fund_capital` (with scalar baseline
  fields `external_pa_capital`, `active_ext_capital`, `internal_pa_capital`).
  For explicit lists of capital values, use a `sweep:` block (scalar fields do
  not accept YAML lists directly).
- **CLI example:**
  ```bash
  pa run --mode capital --config my_params.yml --index data/sp500tr_fred_divyield.csv
  # or run a custom sweep: block directly
  pa sweep --config my_params.yml --index data/sp500tr_fred_divyield.csv --output Sweep.xlsx
  ```
  Example parameter file snippet using a `sweep:` block:
  ```yaml
  analysis_mode: capital
  total_fund_capital: 300.0
  sweep:
    method: grid
    parameters:
      external_pa_capital:
        values: [80, 100]
      active_ext_capital:
        values: [20, 40]
      internal_pa_capital:
        values: [100]
  ```

#### Returns mode
- **Purpose:** Explore how varying return and volatility assumptions affects
  portfolio metrics.
- **Key parameters:** Scalar baseline fields `mu_H_annual`, `sigma_H_annual`,
  `mu_E_annual`, `sigma_E_annual`, `mu_M_annual`, `sigma_M_annual` (or
  `*_monthly`), plus built-in sweep range fields `in_house_return_min_pct` /
  `in_house_return_max_pct` / `in_house_return_step_pct` and
  `in_house_vol_min_pct` / `in_house_vol_max_pct` / `in_house_vol_step_pct`
  (and `alpha_ext_return_*` / `alpha_ext_vol_*`). For explicit custom lists,
  use a `sweep:` block overriding monthly `mu_*` / `sigma_*` fields with
  `pa sweep`.
- **CLI example:**
  ```bash
  pa run --mode returns --config my_params.yml --index data/sp500tr_fred_divyield.csv
  ```
  Example snippet:
  ```yaml
  analysis_mode: returns
  mu_H_annual: 0.04
  sigma_H_annual: 0.01
  in_house_return_min_pct: 4.0
  in_house_return_max_pct: 5.0
  in_house_return_step_pct: 1.0
  in_house_vol_min_pct: 1.0
  in_house_vol_max_pct: 1.0
  in_house_vol_step_pct: 1.0
  ```

#### Alpha shares mode
- **Purpose:** Sweep the alpha/beta splits for external PA and active extension
  managers.
- **Key parameters:** Scalar fields `theta_extpa` (external PA alpha fraction)
  and `active_share`; built-in sweep ranges use `external_pa_alpha_min_pct` /
  `external_pa_alpha_max_pct` / `external_pa_alpha_step_pct` and
  `active_share_min_pct` / `active_share_max_pct` / `active_share_step_pct`, or
  an explicit `sweep:` block.
- **CLI example:**
  ```bash
  pa run --mode alpha_shares --config my_params.yml --index data/sp500tr_fred_divyield.csv
  # or with a sweep: block
  pa sweep --config my_params.yml --index data/sp500tr_fred_divyield.csv --output Sweep.xlsx
  ```
  Example snippet:
  ```yaml
  analysis_mode: alpha_shares
  sweep:
    method: grid
    parameters:
      theta_extpa:
        values: [0.4, 0.6]
      active_share:
        values: [0.5, 0.7]
  ```

#### Vol mult mode
- **Purpose:** Stress test the strategy under higher volatility regimes by
  applying multipliers to all volatilities (`sigma_H`, `sigma_E`, `sigma_M`).
- **Key parameters:** `sd_multiple_min`, `sd_multiple_max`, `sd_multiple_step`.
- **CLI example:**
  ```bash
  pa run --mode vol_mult --config my_params.yml --index data/sp500tr_fred_divyield.csv
  ```
  Example snippet:
  ```yaml
  analysis_mode: vol_mult
  sd_multiple_min: 1.5
  sd_multiple_max: 2.5
  sd_multiple_step: 0.5
  ```

Each sweep mode produces one Excel sheet per parameter combination and an
overall summary table with a risk‑return scatter generated by
`viz.risk_return.make()`.  Start with the CSV templates in `config/` for
ready‑to‑run examples.  The summary sheet lists every scenario so you can quickly
rank them by `AnnReturn` or `ShortfallProb`.

### Interpreting sweep results

After running a sweep the output workbook (e.g. `Sweep.xlsx`) contains one
sheet per parameter combination alongside a `summary` sheet. This sheet
aggregates the headline metrics and embeds a risk‑return scatter so you can
compare scenarios quickly. Sort the table by `AnnReturn` or
`ShortfallProb` to locate the most promising cases.  The same summary DataFrame
works with `viz.surface.make()` or `viz.grid_heatmap.make()` to visualise the
risk/return landscape.
Open the individual sheets named after each parameter set to inspect detailed
metrics.  The sheet names follow the pattern `param=value` so they remain easy to
match against the summary table.

Example command:

```bash
pa run --mode capital --config sweep_capital.yml --output Sweep.xlsx
```

Introductory Tutorials 1‑3 cover the main workflow of implementing a scenario, interpreting the output metrics and visualising risk/return, funding shortfall and tracking error. Later tutorials introduce exports, customisation and stress-testing.

### Introductory Tutorial 1 – Master the Program (5 Parts)

This comprehensive tutorial introduces you to both basic operation and the powerful parameter sweep capabilities. Work through all five parts in order to build complete understanding.

#### Part 1: Basic Program Operation

**Objective**: Run your first simulation and understand the fundamental output structure.

As a new user, start with the simplest possible setup - a minimal "sweep" that tests just one scenario to establish baseline understanding:

1. **Copy the basic template**:
   ```bash
   cp config/params_template.yml my_first_scenario.yml
   ```

2. **Run your first simulation** (minimal single-scenario sweep):
   ```bash
   pa run \
     --config my_first_scenario.yml \
     --index data/sp500tr_fred_divyield.csv \
     --output MyFirstResults.xlsx
   ```

   > **Note**: The CLI runs a minimal returns-mode sweep. Even with single values, it runs silently and saves results to Excel.

3. **Examine the Excel file**: Open `MyFirstResults.xlsx` to see:
   - **Summary Sheet**: Key metrics for all sleeves
   - **Inputs Sheet**: Confirms your configuration parameters
   - **Risk-Return Chart**: Visual representation embedded in Excel

**Success Check**: You should see results for multiple sleeves (Internal PA, External PA, Active Extension, etc.) with realistic financial metrics in the Summary sheet.

#### Part 2: Capital Mode - Allocation Sweeps

**Objective**: Understand how parameter sweeps work by varying capital allocations.

The `--mode=capital` parameter runs multiple scenarios automatically, varying external and active extension capital allocations:

1. **Create a capital sweep config** by copying `params_template.yml`:
   ```bash
   cp config/params_template.yml my_capital_sweep.yml
   ```
   Edit the file to set `analysis_mode: capital` and add a `sweep:` block (or adjust `max_external_combined_pct` / `external_step_size_pct`):
   ```yaml
   analysis_mode: capital
   total_fund_capital: 300.0
   sweep:
     method: grid
     parameters:
       external_pa_capital:
         values: [80, 100, 120]
       active_ext_capital:
         values: [20, 40, 60]
       internal_pa_capital:
         values: [100]
   ```

2. **Run a capital allocation sweep**:
   ```bash
   pa sweep \
     --config my_capital_sweep.yml \
     --index data/sp500tr_fred_divyield.csv \
     --output CapitalSweep.xlsx
   ```

   > **Note**: Parameter sweeps run silently without console output. Check the Excel file for results.

3. **Compare the results**: Notice that `CapitalSweep.xlsx` now contains:
   - Multiple sheets (one per allocation scenario)
   - Summary sheet with all combinations
   - Risk-return chart showing the efficient frontier

**Key Insight**: Capital mode helps you find optimal allocation percentages by testing multiple combinations automatically.


#### Part 3: Alpha Shares Mode - Optimization

**Objective**: Understand alpha vs. beta share allocation and its impact on tracking error.

Use `--mode=alpha_shares` to optimize the split between alpha-generating and beta-matching components:

1. **Create an alpha shares sweep config** by copying `params_template.yml`:
   ```bash
   cp config/params_template.yml my_alpha_sweep.yml
   ```
   Edit to set `analysis_mode: alpha_shares` and add a `sweep:` block for `theta_extpa` and `active_share` (or set `external_pa_alpha_min_pct` / `max` / `step` and `active_share_min_pct` / `max` / `step`):
   ```yaml
   analysis_mode: alpha_shares
   sweep:
     method: grid
     parameters:
       theta_extpa:
         values: [0.4, 0.5, 0.6]
       active_share:
         values: [0.5, 0.6, 0.7]
   ```

2. **Run alpha/beta optimization**:
   ```bash
   pa sweep \
     --config my_alpha_sweep.yml \
     --index data/sp500tr_fred_divyield.csv \
     --output AlphaSweep.xlsx
   ```

   > **Note**: Parameter sweeps run silently. Open the Excel file to see results.

3. **Analyze tracking error trade-offs**: Higher alpha allocation may increase returns but also tracking error.

**Key Insight**: Alpha shares mode helps balance return enhancement with tracking error constraints.

#### Part 4: Vol Mult Mode - Stress Testing

**Objective**: Perform comprehensive stress testing by scaling volatilities.

Use `--mode=vol_mult` to test how your strategy performs under different volatility regimes:

1. **Create a vol mult sweep config** by copying `params_template.yml`:
   ```bash
   cp config/params_template.yml my_vol_sweep.yml
   ```
   Edit to set `analysis_mode: vol_mult` and configure the standard-deviation multiplier range:
   ```yaml
   analysis_mode: vol_mult
   sd_multiple_min: 1.0
   sd_multiple_max: 2.5
   sd_multiple_step: 0.5
   ```

2. **Run volatility stress test**:
   ```bash
   pa run \
     --config my_vol_sweep.yml \
     --index data/sp500tr_fred_divyield.csv \
     --mode vol_mult \
     --output VolStressTest.xlsx
   ```

   > **Note**: Parameter sweeps run silently. Check the output Excel file for results.

3. **Evaluate resilience**: See how your strategy performs in low, normal, and high volatility environments.

**Key Insight**: Vol mult mode reveals how robust your strategy is to changing market volatility.

#### Stress Presets (Quick Scenarios)

For quick, repeatable stress tests you can apply predefined presets that override
the base configuration without building a full sweep. These presets are available
via the CLI (`--stress-preset`) and in the dashboard Stress Lab page.

Available presets:
- **liquidity_squeeze**: Higher financing spikes and jump probabilities.
- **correlation_breakdown**: Force correlations toward 0.95.
- **2008_vol_regime**: Triple sleeve volatilities using the stress multiplier.
- **2020_gap_day**: Deep negative return shock across sleeves.
- **rate_shock**: Higher financing means and volatility.

Example CLI run:
```bash
pa run \
  --config config/params_template.yml \
  --index data/sp500tr_fred_divyield.csv \
  --stress-preset 2008_vol_regime \
  --output StressPreset_2008.xlsx
```

#### Part 5: Returns Mode - Sensitivity Analysis

**Objective**: Explore how different return and volatility assumptions affect outcomes.

Use `--mode=returns` to test various return/volatility scenarios:

1. **Create a returns sweep config** by copying `params_template.yml`:
   ```bash
   cp config/params_template.yml my_returns_sweep.yml
   ```
   Edit to set `analysis_mode: returns`, baseline `mu_H_annual` / `sigma_H_annual`, and return/volatility sweep ranges (in annual %):
   ```yaml
   analysis_mode: returns
   mu_H_annual: 0.04
   sigma_H_annual: 0.01
   in_house_return_min_pct: 3.0
   in_house_return_max_pct: 5.0
   in_house_return_step_pct: 1.0
   in_house_vol_min_pct: 1.0
   in_house_vol_max_pct: 1.5
   in_house_vol_step_pct: 0.5
   ```

2. **Run returns sensitivity analysis**:
   ```bash
   pa run \
     --config my_returns_sweep.yml \
     --index data/sp500tr_fred_divyield.csv \
     --mode returns \
     --output ReturnsSweep.xlsx
   ```

   > **Note**: Parameter sweeps run silently. Open the Excel file to examine the results.

   > **Note**
   > Earlier releases had a bug that prevented `--mode returns` from
   > completing successfully. Update to the latest version of the
   > package before running this sensitivity analysis.

4. **Interpret the results**: The sweep shows how sensitive your strategy is to return assumptions. Higher expected returns generally increase both returns and risks.

**Key Insight**: Returns mode helps stress-test your assumptions about future market performance.

#### Tutorial 1 Summary

You've now mastered:
- ✅ Basic single-scenario operation (Part 1)
- ✅ Capital allocation optimization (Part 2)
- ✅ Alpha/beta split optimization (Part 3)
- ✅ Volatility stress testing (Part 4)
- ✅ Return assumption sensitivity (Part 5)

**Next Steps**: Proceed to Tutorial 2 to learn detailed metric interpretation, or Tutorial 3 to explore the interactive dashboard. All visualization features work with results from any of these five approaches.

**Troubleshooting**:
- If commands fail, ensure you're in the correct directory and virtual environment is activated
- Check that CSV templates exist in the `config/` folder
- Verify `data/sp500tr_fred_divyield.csv` is present
- Use `pa run --help` to see all available options

### Introductory Tutorial 2 – Interpret the Metrics (Risk/Return, Shortfall and Tracking Error)

This tutorial explains how to read the results produced in Tutorial 1 **(any of the five parts)**. Whether you run a single scenario or a multi‑scenario sweep, the core metrics remain the same. Each run generates a Rich table and an Excel workbook capturing the risk/return profile, funding shortfall probability and tracking error for every sleeve.

#### Part A – Single‑Scenario Metrics

Start by copying `config/params_template.yml` to your working folder and
inspect the baseline output metrics:

```bash
pa run \
  --config config/params_template.yml \
  --index data/sp500tr_fred_divyield.csv \
  --output Tutorial2_Baseline.xlsx
```

Open `Tutorial2_Baseline.xlsx` and review `AnnReturn`, `AnnVol`, `VaR`, `BreachProb`, `ShortfallProb` and `TE`. The sample template intentionally exceeds the **3%** tracking‑error budget so you can practise threshold analysis.
`TE` is the annualised volatility of active returns (portfolio minus benchmark). `MaxDD` measures the worst peak-to-trough decline of the compounded wealth path, and `TimeUnderWater` is the fraction of periods where the compounded return is below zero. `ShortfallProb` reports the share of paths whose terminal compounded return falls below the annualised threshold over the full horizon.
`BreachProb` is the share of all simulated months across all paths (i.e., total
path-months) that fall below the breach threshold (default **-2%**) over the
horizon.
The baseline configuration sets tracking error close to **10%** for most agents
so **three out of four** sleeves breach the limit. This deliberate setup shows
how the colour‑coded thresholds highlight problems in the **Summary** sheet.
Use it as a reference point before adjusting parameters to bring TE back under
the 3% cap.

#### Part B – Capital Allocation Sweep

Use the parameter sweep engine to explore multiple funding levels automatically:

```bash
# Create a capital sweep config
cp config/params_template.yml my_capital_sweep.yml
# Edit my_capital_sweep.yml: set analysis_mode: capital and add ranges

# Run the sweep
pa run \
  --config my_capital_sweep.yml \
  --mode capital \
  --index data/sp500tr_fred_divyield.csv \
  --output Tutorial2_CapitalSweep.xlsx
```

The workbook now contains one sheet per allocation scenario plus a
consolidated **Summary** table. Supply an explicit `--output` file name so
earlier runs remain accessible, then sort the table by `TE` or
`ShortfallProb` to find compliant cases.

#### Part C – Advanced Sweeps

Analyse alpha share optimisation and volatility stress testing with unique
output names so previous results are preserved:

```bash
# Create sweep configs from the base template
cp config/params_template.yml my_alpha_sweep.yml
cp config/params_template.yml my_vol_sweep.yml
# Edit my_alpha_sweep.yml: set analysis_mode: alpha_shares and add ranges
# Edit my_vol_sweep.yml: set analysis_mode: vol_mult and add multipliers

# Run the sweeps
pa run --config my_alpha_sweep.yml --mode alpha_shares --index data/sp500tr_fred_divyield.csv --output Tutorial2_AlphaSweep.xlsx
pa run --config my_vol_sweep.yml --mode vol_mult --index data/sp500tr_fred_divyield.csv --output Tutorial2_VolSweep.xlsx
```

These sweeps can generate dozens of scenarios (up to 200 depending on the template). Apply the same threshold checks as in Part B and compare results across sheets.

#### Part D – Multi‑Scenario Analysis Tips

1. **Compare to thresholds** – verify `ShortfallProb` against the limits defined in `config_thresholds.yaml` and examine `TE` to ensure each sleeve stays within budget.
2. **Filter combinations** – in the **Summary** sheet, filter by `TE < 0.03` and low `ShortfallProb` values to highlight promising parameter sets. Apply conditional formatting so out-of-budget values appear in red.
3. **Multi-sheet comparisons** – create a pivot table of `AnnReturn`, `TE` and `ShortfallProb` by scenario name. This helps spot parameter ranges that satisfy all thresholds simultaneously.
4. **Iterate quickly** – adjust the template, rerun the CLI and repeat the analysis until most scenarios comply with your risk limits.
5. **Interpret severity** – as a rule of thumb, `TE` below **3%** and `ShortfallProb` under **5%** are considered healthy. Values above roughly **5% TE** or **10% shortfall** usually require re‑tuning the parameters or reducing risk exposure.
6. **Action plan for breaches** – filter the Summary sheet for `TE > 0.03` or
   `ShortfallProb > 0.05`. Adjust capital allocations or return assumptions for
   those scenarios and run another sweep. Repeat until the majority of results
   fall in the green or amber zones.
7. **Document results** – record which parameter combinations pass all
   thresholds and escalate persistent breaches to your risk committee for
   further review.

`ShortfallProb` is a mandatory metric. If you omit it from `risk_metrics` the CLI raises a validation error. The dashboard uses the same threshold file so colours remain consistent. Refer back to the *Configuration template quick reference* for the full list of templates.
### Introductory Tutorial 3 – Visualise the Results (Dashboard and Scripts)

This tutorial shows how to visualise the metrics produced in Tutorial 1 (all 5 parts) and Tutorial 2. The dashboard works with results from any mode—single scenarios, capital sweeps, returns analysis, alpha optimization or volatility stress tests. After generating an output file you can start an interactive dashboard to explore the portfolio behaviour visually. Follow these steps:

1. **Launch the dashboard** – either add `--dashboard` to the CLI call or run
   `streamlit run dashboard/app.py` manually. A quick command is:
   ```bash
   pa run \
     --config config/params_template.yml \
     --index data/sp500tr_fred_divyield.csv \
     --output DashboardDemo.xlsx \
     --dashboard
   ```
   If you installed the package manually make sure `streamlit` is available:
   ```bash
   pip install streamlit kaleido
   ```
2. **Load your results** – enter the path to `Outputs.xlsx` in the sidebar. If a
   matching `Outputs.parquet` file exists the dashboard enables additional
   charts. Parameter sweep files (typically 38–183 KB) automatically expose a
   **Scenario** selector so you can browse dozens of combinations.
3. **Add path data for advanced charts** – include the `--pivot` flag when
   running the CLI so an `AllReturns` sheet is saved. Convert that sheet to
   `Outputs.parquet` using pandas and place it in the same folder as the Excel
   file. The Parquet file must share the same base name as the workbook (for
   example `Outputs.parquet`) so the dashboard loads it automatically.
4. **Explore the tabs** – the headline view shows a risk‑return scatter while
   other tabs display cumulative funding (`Funding fan`), final return
   distributions (`Path dist`) and a raw **Diagnostics** table. When a sweep file
   is loaded use the **Scenario** dropdown to compare up to 200 combinations.
   Threshold lines from `config_thresholds.yaml` highlight compliant cases. Two
   download buttons let you save the headline PNG chart and the Excel file
   directly from the browser. Tick **Auto‑refresh** to reload the data
   periodically while a long simulation runs. **PNG downloads require a local
   Chrome/Chromium installation and the `kaleido` package**, otherwise the
   export button will fail silently.

### Sidebar Controls

- **Results file** – text box to locate the Excel output.
- **Months** – slider to limit the number of months shown.
- **Agents** – choose which sleeves to display.
- **Risk‑free rate** – for any excess return calculations.
- **Auto‑refresh** – polls the file every few seconds so the dashboard updates while simulations run.
- **Scenario** – appears when a parameter sweep file is loaded; pick a combination to display in the charts.

Two download buttons allow you to save the headline PNG chart and the Excel file.

### Introductory Tutorial 4 – Exporting Charts

The CLI can create static images or PPTX packs as part of a run. Combine the following flags as needed:

```text
--png  --pdf  --pptx  --html  --gif  --alt-text "Description"
```

`--html` saves an interactive Plotly page, while `--gif` exports an animation of monthly paths.  The optional `--alt-text` flag attaches descriptive text to HTML and PPTX exports so charts remain accessible.  You can also run `scripts/visualise.py` after a simulation to generate additional charts from the saved output files.

Use the format that best suits your audience:

- **HTML** – interactive analysis and sharing with colleagues
- **PNG** – quick static images for documentation
- **PDF** – immutable reports for compliance
- **PPTX** – presentation-ready slides
- **GIF** – short path animations

Always include meaningful `--alt-text` so exported figures remain accessible.

When running a parameter sweep you can include the same export flags to produce a presentation deck for every scenario automatically.  The CLI names the PPTX after your `--output` file so a single command generates both the Excel workbook and a slide pack:

```bash
# Create and run a capital sweep with PPTX export
pa run \
  --config my_capital_sweep.yml \
  --mode capital \
  --pptx --output CapitalSweep.xlsx
```

This writes `CapitalSweep.pptx` alongside the Excel results with one slide per scenario.

You can combine multiple export flags to create a full set of images at the same time:

```bash
# Run with multiple export formats
pa run \
  --config my_alpha_sweep.yml \
  --mode alpha_shares \
  --png --pdf --pptx --output AlphaSweep.xlsx
```

For even larger sweeps you can loop over the summary table and call
`export_bundle.save` for each scenario to create a gallery of charts or a deck of
slides:

```python
import pandas as pd
from pa_core.viz import risk_return, export_bundle

df_summary = pd.read_excel("AlphaSweep.xlsx", sheet_name="Summary")
for label, df in df_summary.groupby("Scenario"):
    fig = risk_return.make(df)
    export_bundle.save([fig], f"plots/{label}")
```

The files are written under a `plots/` directory with names such as `summary.png`,
`summary.pdf` and `summary.pptx`. When run on a parameter sweep the PPTX contains one
slide per scenario so you can distribute a ready‑made presentation.

#### Committee-Ready Export Packet

For comprehensive reporting, use the `--packet` flag to generate a professional export package containing both a PowerPoint presentation and enhanced Excel workbook:

```bash
# Generate committee packet for parameter sweep
pa run \
  --config my_first_scenario.yml \
  --index data/sp500tr_fred_divyield.csv \
  --packet --output CommitteeReport.xlsx
```

This creates two files:
- `CommitteeReport.pptx` - Professional presentation with title slide, executive summary, risk-return charts, and parameter appendix
- `CommitteeReport.xlsx` - Enhanced Excel workbook with executive summary sheet, detailed formatting, and all underlying data

The export packet includes:

**PowerPoint Features:**
- Professional title slide for committee presentation
- Executive summary with key metrics and parameters
- Risk-return visualizations with accessibility alt-text
- Detailed parameter appendix for transparency

**Excel Features:**
- Executive Summary sheet with key metrics
- Enhanced formatting with professional styling
- All original data sheets and analysis results
- Auto-sized columns and frozen headers

**Accessibility Support:**
Add descriptive text for screen readers and accessibility compliance:

```bash
pa run \
  --config scenario.yml \
  --index data.csv \
  --packet --alt-text "Risk-return analysis showing efficient frontier" \
  --output AccessibleReport.xlsx
```

**Dashboard Export:**
The Streamlit dashboard also includes an "Export Committee Packet" button on the Results page for one-click generation of professional reports.

On the **Results** page, the **Compare with** drop-down lists earlier runs in the same output tree whose `manifest.json` files can be read. Each entry shows the run timestamp and the prior output workbook file name. The list defaults to the prior run recorded in the current manifest's `previous_run` field when that manifest is still available; otherwise it starts on **None**. Picking a run updates configuration and metric comparison tables, the LLM comparison panel, and the committee packet export for this session only. The choice is stored in Streamlit session state and never written back to either manifest.

> **Dependency Note**
> PNG/PDF/PPTX exports require the `kaleido` Python package and a local Chrome/Chromium install.
> Install Kaleido (preferred static renderer) with:
> ```bash
> pip install kaleido
> ```
> Then install Chrome/Chromium if not already present:
> ```bash
> sudo apt-get install -y chromium-browser
> ```
> Static export attempts log a warning if Chrome is missing, and the PNG/PDF/PPTX files are not created. Check the console output for these warnings if no image appears.

### Tutorial 5 – Generate Custom Visualisations

Use `scripts/visualise.py` to build plots outside the dashboard. The script
reads the Excel output along with an optional `.parquet` file of raw paths and
can export any Plotly figure. Some plots such as `fan` and `path_dist` require
the Parquet file, so convert the `AllReturns` sheet if you plan to use them.
Pass one of the following names to `--plot`:
`risk_return`, `risk_return_bubble`, `fan`, `path_dist`, `corr_heatmap`,
`sharpe_ladder`, `rolling_panel`, `rolling_var`, `breach_calendar`, `overlay`,
`overlay_weighted`, `category_pie`, `gauge`, `waterfall`, `surface`,
`grid_heatmap`, `scenario_slider`, `scenario_viewer`, `surface_animation`,
`surface_slice`, `crossfilter`, `hover_sync`, `grid_panel`, `scenario_play`,
`spark_matrix`, `weighted_stack`, `geo_exposure`, `seasonality_heatmap`,
`beta_te_scatter`, `milestone_timeline`, `mosaic`, `metric_selector`,
`boxplot`, `delta_heatmap`, `quantile_band`, `triple_scatter`,
`radar`, `scatter_matrix`, `parallel_coords`, `data_table`,
`capital_treemap`, `corr_network`, `beta_heatmap`, `factor_bar`,
`multi_fan`, `beta_scatter`, `factor_matrix`, `te_cvar_scatter`,
`quantile_fan`, `sunburst`, `horizon_slicer`, `inset`, `data_quality`,
`live`, `bookmark`, `widgets`, `pdf_export`, `pdf_report`, `funnel`,
`rank_table`, `exposure_timeline`, `rolling_corr_heatmap`,
`moments_panel`, `factor_timeline`.

Common plot types and when to use them:

- `risk_return` – scatter of annualised return vs volatility with TE/ER guides.
- `fan` – cumulative-return fan with median and confidence bands.
- `path_dist` – histogram or CDF of final returns to check skew.
- `corr_heatmap` – monthly-return correlation matrix.
- `sharpe_ladder` – bar ranking agents by Sharpe ratio.
- `rolling_panel` – drawdown, TE and Sharpe metrics over time.
- `surface` – 3‑D risk/return surface from parameter sweeps.
- `category_pie` – donut summarising capital allocation by agent.
- `overlay` – line chart comparing cumulative paths across agents.
- `waterfall` – bar series illustrating capital contributions step by step.
- `gauge` – single-value dial highlighting risk or return versus a target.
- `moments_panel` – dashboard view of rolling mean, volatility and skew.
- `rolling_corr_heatmap` – time-series heatmap showing correlation drift.
- `weighted_stack` – stacked bars with width scaled by horizon length.
- `geo_exposure` – choropleth or scatter map highlighting exposures by region.
- `seasonality_heatmap` – monthly returns by year to reveal seasonal patterns.
- `beta_te_scatter` – scatter of beta exposure versus tracking error.
- `milestone_timeline` – annotate funding events on the cumulative-return fan.
- `mosaic` – coloured tile grid of final-return probabilities.
- `metric_selector` – widget to swap the risk-return chart’s y-axis metric.
- `boxplot` – boxplot of monthly returns for each agent.
- `delta_heatmap` – diverging-colour grid showing differences between two sweeps.
- `quantile_band` – rolling quantile ribbon around the median path.
- `triple_scatter` – 3‐D scatter of tracking error, beta and excess return.
- `radar` – radar chart comparing multiple metrics across scenarios.
- `scatter_matrix` – grid of pairwise scatter plots to inspect correlations.
- `parallel_coords` – parallel‑coordinates view of metrics for many scenarios.
- `data_table` – sortable table with a built‑in CSV download button.
- `capital_treemap` – hierarchical view of capital allocation by agent.
- `corr_network` – network graph linking agents with high correlations.
- `beta_heatmap` – heatmap tracking beta exposures over time.
- `factor_bar` – grouped bar chart of factor exposures by agent.
- `multi_fan` – overlapping confidence bands for multiple horizons.
- `beta_scatter` – scatter of beta versus tracking error sized by capital.
- `factor_matrix` – heatmap summarising factor sensitivities.
- `te_cvar_scatter` – scatter comparing tracking error to CVaR.
- `quantile_fan` – fan chart using custom quantile levels.
- `sunburst` – return-attribution sunburst across sleeves and sub-strategies.
- `horizon_slicer` – slider widget to focus on a subset of months.
- `inset` – zoomed-in inset highlighting a volatile region of a chart.
- `data_quality` – heatmap of missing data or anomalies by date.
- `live` – connect a figure to a WebSocket feed for real-time updates.
- `bookmark` – save and reload figure state as a JSON blob.
- `widgets` – `ipywidgets` wrappers for interactive parameter tweaks.
- `pdf_export` – save interactive HTML inside a PDF file.
- `pdf_report` – multi-page PDF combining several figures.
- `funnel` – visualise how cumulative-return dispersion widens over time.
- `rank_table` – sortable table ranking scenarios by a chosen metric.
- `exposure_timeline` – stacked area chart of capital deployment over time.
- `factor_timeline` – line chart of factor exposures month by month.
Run `python scripts/visualise.py --help` to list all available plot names and options.
Combine with `--png`, `--pdf`, `--pptx`, `--html`, `--gif` and an optional
 `--alt-text` description to save images:

```bash
python scripts/visualise.py \
  --plot overlay \
  --xlsx Outputs.xlsx \
  --png --alt-text "Overlay of median paths"
```

To animate precomputed frames, try the `scenario_slider` plot:

```bash
python scripts/visualise.py \
  --plot scenario_slider \
  --xlsx Outputs.xlsx \
  --gif --alt-text "Scenario slider"
```
GIF exports rely on Chrome and Kaleido. If these are missing the script logs a
warning and no file is created. Check the console output for these warnings if
no GIF appears.

If your Excel file includes an `AllReturns` sheet, convert it to Parquet first:

```python
import pandas as pd

df = pd.read_excel("Outputs.xlsx", sheet_name="AllReturns")
df.to_parquet("Outputs.parquet")
```

Place both files in the same folder and rerun the script to access path based
charts such as the funding fan or return histogram.

#### Bulk charts from sweep files

Parameter sweeps often produce workbooks with dozens or even hundreds of
scenarios.  You can loop over the summary table to generate a gallery of charts
automatically.  The example below saves one risk‑return figure per scenario:

```python
import pandas as pd
from pa_core.viz import risk_return, export_bundle

df_summary = pd.read_excel("Sweep.xlsx", sheet_name="Summary")
for label, df in df_summary.groupby("Scenario"):
    fig = risk_return.make(df)
    export_bundle.save([fig], f"plots/{label}")
```

This produces a folder of charts for every scenario in the sweep so you can compare results side by side.

### Tutorial 6 – Implement a New Agent

1. Create a new class under `pa_core/agents/` that subclasses `BaseAgent` and implement `monthly_returns` to return an `(n_sim, n_months)` array.
2. Register the class in `_AGENT_MAP` inside `pa_core/agents/registry.py`.
3. **Convenience fields still work** – you can keep the legacy capital/share fields without defining `agents`:
   ```yaml
   external_pa_capital: 100.0
   active_ext_capital: 50.0
   internal_pa_capital: 150.0
   total_fund_capital: 300.0
   w_beta_H: 0.5
   w_alpha_H: 0.5
   theta_extpa: 0.5
   active_share: 0.5
   ```
4. **Extend the configuration** – add your agent entry to the `agents` list in YAML. Each entry uses `{name, capital, beta_share, alpha_share, extra}`:
   ```yaml
   agents:
     - name: MyAgent
       capital: 25.0
       beta_share: 0.08
       alpha_share: 0.02
       extra:
         my_agent_param: 0.5
   ```
5. (Optional) Keep the convenience fields for the core sleeves and append your custom agent in mixed mode:
   ```yaml
   external_pa_capital: 100.0
   active_ext_capital: 50.0
   internal_pa_capital: 150.0
   total_fund_capital: 300.0

   agents:
     - name: MyAgent
       capital: 25.0
       beta_share: 0.08
       alpha_share: 0.02
       extra: {}
   ```

6. Run the CLI again and the sleeve will automatically appear in the outputs.

```python
# pa_core/agents/my_agent.py
from pa_core.agents.base import BaseAgent


class MyAgent(BaseAgent):
    def monthly_returns(self, r_beta, alpha_stream, financing):
        # compute returns for each simulation and month
        return r_beta + alpha_stream - financing
```

7. **Run a parameter sweep** – create a CSV file `custom_agent_sweep.csv`
   with a `my_agent_capital` column listing the allocations you wish to
   test. Execute the CLI in capital mode to iterate over each row:

```bash
# Convert CSV to YAML first
pa-convert-params custom_agent_sweep.csv custom_agent_sweep.yml

# Run the sweep
pa run \
  --mode capital \
  --config custom_agent_sweep.yml \
  --output MyAgentSweep.xlsx
```

8. **Visualise the results** – load `MyAgentSweep.xlsx` in the dashboard
   or build charts manually:

```python
import pandas as pd
from pa_core.viz import risk_return

df = pd.read_excel("MyAgentSweep.xlsx", sheet_name="Summary")
fig = risk_return.make(df)
fig.write_image("plots/my_agent_sweep.png")
```

Use these outputs to compare performance across the range of capital
allocations and identify optimal settings for your custom agent.

8. **Add custom metrics** – extend the summary table with additional
   calculations before plotting. For example:

```python
df = pd.read_excel("MyAgentSweep.xlsx", sheet_name="Summary")
df["ReturnOverRisk"] = df["AnnReturn"] / df["AnnVol"]
fig = risk_return.make(df)
fig.write_image("plots/my_agent_custom.png")
```

### Tutorial 7 – Customise Visual Style

Colours, fonts and traffic-light thresholds load from `config_theme.yaml` and `config_thresholds.yaml`. Edit these files before running the CLI or dashboard to adjust palettes or risk limits. After editing, reload the dashboard or call `pa_core.viz.theme.reload_theme()` from Python.
The theme file now accepts `paper_bgcolor` and `plot_bgcolor` keys so you can
match the dashboard background to corporate colours.

```yaml
# config_thresholds.yaml
shortfall_green: 0.05
shortfall_amber: 0.10
```

### Example workflow

To apply a custom theme when analysing a parameter sweep, load your YAML file
before generating figures:

```python
from pa_core.viz import theme, risk_return
import pandas as pd

theme.load_theme("my_theme.yaml")
df_summary = pd.read_excel("Sweep.xlsx", sheet_name="Summary")
fig = risk_return.make(df_summary)
fig.write_image("plots/sweep.png")
```
Reload different theme files inside a loop to style each scenario in a
parameter sweep automatically.

### Scenario-specific styling

You can apply a different theme to each scenario in a parameter sweep to create
branded reports for multiple clients. Store the YAML theme files in a folder and
reload them during iteration:

```python
from pa_core.viz import theme, risk_return, export_bundle
import pandas as pd

df_summary = pd.read_excel("Sweep.xlsx", sheet_name="Summary")

for scenario, df in df_summary.groupby("Scenario"):
    theme.load_theme(f"themes/{scenario}.yaml")
    fig = risk_return.make(df)
    export_bundle.save([fig], f"plots/{scenario}")
```

The threshold colours come from `config_thresholds.yaml`, so you can adjust that
file alongside each theme to highlight compliance for different risk limits.

## Dashboard Views

The dashboard contains four tabs, each aimed at a different angle on portfolio behaviour.

### Regime Switching via Wizard

The Scenario Wizard (Step 3: Return & Risk) includes a **Regime Switching** expander. Enable the toggle and provide both a regimes list and a transition matrix. The YAML below shows a minimal two-regime example that the wizard persists into the generated `ModelConfig`:

```yaml
regimes:
  - name: Calm
    idx_sigma_multiplier: 0.8
  - name: Stressed
    idx_sigma_multiplier: 1.3
regime_transition:
  - [0.9, 0.1]
  - [0.2, 0.8]
regime_start: Calm
```

The transition matrix must be square and each row should sum to 1.0. Leave `regime_start` blank to let the model default to the first regime.

### Headline

Displays a **risk‑return scatter** where each agent is a coloured marker. The "sweet‑spot" rectangle highlights the desired tracking‑error and excess‑return range. Use this view to compare risk and expected return across investment options.

### Funding fan

Shows the distribution of cumulative returns as a ribbon around the median path. The widening band illustrates potential funding shortfall or surplus over time. This helps gauge drawdown risk.

### Path dist

Plots a histogram of final returns with an optional CDF overlay. Switch views to estimate the probability of breaching a given return level.

### Diagnostics

Lists the raw summary table for reference and allows quick export.

These visual tools complement the Excel output by making it easy to spot how reallocating capital or adjusting assumptions shifts the risk/return profile of the three sleeves.

### Tutorial 8 – Stress-Test Your Assumptions

After completing the tutorials you can stress‑test your assumptions by **automating parameter sweeps**. Create a sweep config from `params_template.yml` and choose a mode such as `returns` or `capital` to run dozens of scenarios in a single command. Always set `--output` so the results are saved to a unique workbook instead of overwriting `Outputs.xlsx`:

```bash
# Create a returns sweep config for stress testing
cp config/params_template.yml my_stress_test.yml
# Edit my_stress_test.yml: set analysis_mode: returns and add ranges

# Run stress test
pa run \
  --mode returns \
  --config my_stress_test.yml \
  --output StressTest.xlsx
```
The CLI names each sheet after its parameter set so the tabs match the rows in the `Summary` table. Use helpers like `viz.surface.make()` or `viz.grid_heatmap.make()` to visualise the landscape and spot parameter combinations that exceed the thresholds defined in `config_thresholds.yaml`.

Open the `Summary` sheet to filter by `TE` and `ShortfallProb`, or load the file in the dashboard where the **Scenario** selector lets you compare paths and metrics side by side.  The dashboard supports up to 200 scenarios so you can inspect stress-test results interactively.

To compare two stress-test runs directly, load the `Summary` sheet from each workbook and generate a diverging-colour grid with `viz.delta_heatmap.make()`:

```python
import pandas as pd
from pa_core.viz import delta_heatmap

base = pd.read_excel("StressTest_base.xlsx", sheet_name="Summary")
alt = pd.read_excel("StressTest_alt.xlsx", sheet_name="Summary")
fig = delta_heatmap.make(base, alt, value="Sharpe")
fig.write_image("plots/delta_heatmap.png")
```

The heatmap highlights where the alternative parameter set improves or worsens key metrics relative to the baseline.

### Tutorial 9 – Save Everything with Export Bundles

Use the `viz.export_bundle.save` helper to output PNG, HTML and JSON files for multiple figures at once. Pass a list of figures and a file stem:

```python
from pa_core.viz import export_bundle, risk_return, fan

figs = [risk_return.make(df_summary), fan.make(df_paths)]
export_bundle.save(figs, "plots/summary")
```

The helper writes the files under `plots/` so you can archive an entire run with one call. Combine this with the CLI export flags when you need a full set of images.

When working with parameter sweeps, loop over each scenario to save figures with meaningful names:

```python
for label, df in sweep_dfs.items():
    figs = [risk_return.make(df), fan.make(paths[label])]
    export_bundle.save(figs, f"plots/{label}")
```

This produces a folder of charts for every scenario in the sweep so you can compare results side by side.

### Tutorial 10 – Explore the Chart Gallery

A Jupyter notebook `viz_gallery.ipynb` at the project root demonstrates every chart function. Launch it after installing the package in editable mode:

```bash
pip install -e .
jupyter notebook viz_gallery.ipynb
```

Generate a small results file first so the notebook has real data to display:

```bash
pa run --config params_template.yml \
  --index data/sp500tr_fred_divyield.csv --output GalleryDemo.xlsx
```

Open `viz_gallery.ipynb`, load `GalleryDemo.xlsx` (and `GalleryDemo.parquet` if
you exported path data) and experiment with the cells.  The notebook shows how
to save figures using `export_bundle.save` or `scripts/visualise.py` so you can
batch export a gallery of charts. Adjust the parameters to see how colours and
thresholds react. Recent additions include advanced plots such as
`overlay`, `category_pie`, `gauge`, `waterfall`, `moments_panel`,
`scenario_slider`, `scenario_viewer`, `scenario_play`, `spark_matrix`,
`weighted_stack`, `geo_exposure`, `seasonality_heatmap`, `beta_te_scatter`,
`milestone_timeline`, `mosaic`, `metric_selector`, `boxplot`, `delta_heatmap`,
`quantile_band` and `triple_scatter`. Browse the notebook for examples and try
widgets like `crossfilter` and `hover_sync`.

Parameter sweep workbooks such as `CapitalSweep.xlsx` can also be loaded into
the notebook.  Use the `Summary` sheet or individual scenario tabs to compare
multiple combinations side by side and save a gallery of charts for the full
sweep.

### Tutorial 11 – Run Parameter Sweeps

The model now supports automated sweeps across key parameters. Supply a CSV or YAML file with lists of values and set `--mode` to iterate through each combination. The CLI writes a workbook summarising every run and embeds a risk‑return scatter so you can compare scenarios quickly.

Example command:

```bash
pa run --mode returns --config sweep_returns.yml --output Sweep.xlsx
```

Each sheet in `Sweep.xlsx` corresponds to one parameter set while the `summary` sheet aggregates the metrics. Use helpers like `viz.surface.make()` or `viz.grid_heatmap.make()` on the summary table to visualise the landscape.

### Tutorial 12 – Export a PowerPoint Report

Need presentation-ready slides? Include the `--pptx` flag when running the CLI and a `board_pack.pptx` file will be created with the headline charts.

```bash
pa run --config my_params.yml --index data/sp500tr_fred_divyield.csv --pptx
```

To customise which figures appear, call the helper in Python:

```python
from pa_core.viz import pptx_export, risk_return, category_pie

figs = [risk_return.make(df_summary), category_pie.make(capital_map)]
pptx_export.save(figs, "my_pack.pptx")
```

Use `--alt-text` with the CLI if you want descriptive captions embedded for accessibility.

### Tutorial 13 – Weighted Risk‑Return Bubble

When sleeve capital varies it can help to scale each point by investment weight.
`viz.risk_return_bubble.make` behaves like `risk_return.make` but expects a
`Capital` column and draws each marker sized by that value. Use this view to
highlight which agents dominate the portfolio.

```python
from pa_core.viz import risk_return_bubble

fig = risk_return_bubble.make(df_summary)
fig.show()
```

### Tutorial 14 – Rolling VaR Timeline

Visualise how tail risk evolves over time with
`viz.rolling_var.make(df_paths, window=12)`. The helper computes the
rolling Value at Risk (or CVaR) over the chosen horizon and plots it as a
line chart.

```python
from pa_core.viz import rolling_var

fig = rolling_var.make(df_paths, window=12)
fig.show()
```

## Sensitivity Tornado + Attribution (CLI and Exports)

Use the sensitivity flag to compute one‑factor deltas for key parameters and render a tornado chart. When combined with the packet export, the PPTX includes:

- Executive summary slide
- Sensitivity Tornado (largest absolute deltas first)
- Return attribution sunburst by sleeve (Beta / Alpha / Financing)

Outputs also include Excel sheets: Sensitivity, Attribution, and RiskAttribution when data is available. When present, the AgentSemantics sheet summarizes how agent coefficients map to capital shares and flags material mismatches.

When correlation repair is applied, the Excel export adds four diagnostic sheets: `CorrInput` (pre-repair matrix), `CorrUsed` (post-repair matrix), `CorrDelta` (post minus pre), and `CorrRepairInfo` (one-row summary with mode, method, shrinkage, min eigenvalues, and max delta).

### AgentSemantics sheet (Excel)

The AgentSemantics sheet is generated during export using the resolved agent configuration. It provides a per-agent mapping of capital allocations to the coefficients used in the simulation along with a mismatch indicator.

**Columns**
- `Agent`: sleeve name
- `capital_mm`: capital allocated to the sleeve
- `implied_capital_share`: `capital_mm / total_fund_capital`
- `beta_coeff_used`: beta exposure coefficient used in the simulation
- `alpha_coeff_used`: alpha exposure coefficient used in the simulation
- `financing_coeff_used`: financing drag coefficient used in the simulation
- `notes`: guidance for custom/unknown agents
- `mismatch_flag`: `True` if the agent's implied capital share differs materially from its share mapping

**Mismatch detection rules (tolerance 1e-6)**
- `ExternalPA`, `ActiveExt`, `InternalBeta`: compare `implied_capital_share` to `beta_share`
- `InternalPA`: compare `implied_capital_share` to `alpha_share`
- `Base` and unknown/custom agents: `mismatch_flag` remains `False` (custom agents add a note explaining that semantics depend on implementation)

**Example use cases**
- Validate that capital weights and share inputs are aligned after configuration changes.
- Diagnose unexpected allocation effects (e.g., when `ExternalPA` beta share no longer matches capital input).
- Document custom agent behavior by checking the `notes` column.

Example readout:

```text
Agent        implied_capital_share  beta_coeff_used  alpha_coeff_used  mismatch_flag  notes
ExternalPA   0.20                   0.20             0.05              False          ""
InternalPA   0.10                   0.00             0.10              False          ""
CustomSleeve 0.15                   0.12             0.03              False          Custom agent; semantics depend on implementation.
```

Example:

```bash
pa run \
   --config config/params_template.yml \
   --index data/sp500tr_fred_divyield.csv \
   --sensitivity \
   --packet \
   --output Results.xlsx
```

Notes
- Static PPTX/PNG/PDF exports require a renderer (Chromium/Chrome + kaleido). If missing, the CLI prints an actionable error.
- The tornado bars are sourced from the absolute delta column (DeltaAbs) produced by the sensitivity analysis.
- The attribution table decomposes annual return into Beta, Alpha and Financing contributions per sleeve; a risk‑attribution table (volatility and TE approximations) is added when available.

## Sleeve Attribution Methodology

The attribution module (`pa_core/reporting/attribution.py`) provides three complementary decompositions to answer "which sleeve is driving my results?"

### Return Contribution

**Function**: `compute_sleeve_return_contribution()`

Each sleeve's return contribution is computed as its arithmetic mean monthly return scaled to annual:

$$\text{Contribution}_i = \bar{r}_i \times 12$$

where $\bar{r}_i$ is the mean monthly return for sleeve $i$. Contributions sum to the total portfolio return within floating-point tolerance, enabling users to see which sleeves add or subtract value.

### Return Attribution (Component Breakdown)

**Function**: `compute_sleeve_return_attribution()`

For detailed analysis, each sleeve's return is further decomposed into:
- **Beta**: Exposure to index return ($w_i \times \mu_{\text{idx}}$)
- **Alpha**: Exposure to sleeve-specific alpha stream ($w_i \times \theta_i \times \mu_{\alpha}$)
- **Financing**: Financing drag on beta portion ($-w_i \times \mu_{\text{fin}}$)

This allows users to understand not just which sleeves contribute, but *how* they contribute (market exposure vs. skill vs. cost).

Attribution uses a **ResidualBeta** sleeve for any leftover capital after ExternalPA, ActiveExt, and InternalPA allocations. This is distinct from the simulation's **InternalBeta** agent, which represents margin-backed capital injected when margin requirements are non-zero. In discussions, this attribution leftover is sometimes called **UnexplainedBeta**, but reports label it **ResidualBeta** to avoid implying unexplained performance.

Naming criteria (term collision): a term collision exists when the same label is used for different concepts in the codebase, with different inputs or accounting, such that a report reader could not tell which meaning is intended. Collisions must be resolved by renaming the attribution label or by explicitly documenting the distinction.

**Simulation InternalBeta (margin-backed capital)**: a modeled agent that exists only when `margin_requirement > 0`; it represents capital injected to satisfy margin, and it participates in simulated beta/financing returns. Example: if `total_fund_capital = 500` and `margin_requirement = 25`, the simulator injects an InternalBeta agent with 25 of capital and reports its beta/financing returns.

**Attribution UnexplainedBeta (leftover allocation)**: a reporting-only label for capital not allocated to ExternalPA, ActiveExt, or InternalPA, used solely to balance attribution math; it is not a simulated agent and does not imply unexplained skill. Example: with `total_fund_capital = 500`, `ExternalPA = 100`, `ActiveExt = 100`, and `InternalPA = 50`, the leftover allocation is `250` and is reported as ResidualBeta (sometimes referred to as UnexplainedBeta) in attribution tables.

### Tracking Error Attribution

**Function**: `compute_sleeve_risk_attribution()`

TE attribution uses covariance-based decomposition. For each sleeve with beta exposure $b$ and alpha volatility $\sigma_\alpha$:

$$\text{Var}(R_i - I) = (b-1)^2 \sigma_I^2 + \sigma_\alpha^2 + 2(b-1)\rho_{I,\alpha}\sigma_I\sigma_\alpha$$

The annualized TE approximation is $\sqrt{12} \times \sqrt{\text{Var}(R_i - I)}$.

Additional metrics reported:
- **BetaVol**: $\sqrt{12} \times |b| \times \sigma_I$ (beta contribution to volatility)
- **AlphaVol**: $\sqrt{12} \times \sigma_\alpha$ (alpha contribution to volatility)
- **CorrWithIndex**: Correlation of sleeve return with index

### CVaR Contribution (Euler Decomposition)

**Function**: `compute_sleeve_cvar_contribution()`

Marginal CVaR uses the Euler decomposition property: the conditional expectation of each sleeve's return in the portfolio tail:

$$\text{CVaR}_i = E[r_i \mid R_{\text{portfolio}} < \text{VaR}]$$

By construction, sleeve CVaR contributions sum exactly to the portfolio CVaR, satisfying the Euler homogeneity property. This answers "how much does each sleeve contribute to tail risk?"

### Output Formats

Attribution results are available in:
1. **Excel workbook**: `sleeve_attribution` sheet with per-sleeve breakdown
2. **Sunburst chart**: Visual decomposition via `pa_core.viz.sunburst`
3. **Run exports**: Attribution and RiskAttribution sheets in the output workbook when data is available (no separate `pa run` flag)

## Constraint‑aware Sleeve Suggestor & Trade‑off Table

The sleeve suggestor proposes feasible ExternalPA / ActiveExt / InternalPA capital combinations that satisfy risk constraints. By default it uses a grid search, but you can enable an optimizer (requires SciPy) that uses a coarse convex surrogate to target higher‑return allocations, with automatic fallback to the grid if the optimizer fails.

The constraint inputs above are always used by the suggestor. If you also want a single run to fail when constraints are breached, set `sleeve_validate_on_run: true` in the scenario config and choose a `sleeve_constraint_scope` (`total` or `per_sleeve`) alongside the `sleeve_max_*` limits.

Interactive suggest‑and‑apply flow:

```bash
pa run \
   --config config/params_template.yml \
   --index data/sp500tr_fred_divyield.csv \
   --suggest-sleeves \
   --optimize \
   --max-te 0.03 \
   --max-breach 0.05 \
   --max-cvar 0.04 \
   --sleeve-step 0.25 \
   --output SleeveRun.xlsx
```

- The CLI prints a ranked table of feasible combinations and prompts you to select a row to apply and continue with the run.
- Optional bounds per sleeve (mm capital): `--min-external/--max-external/--min-active/--max-active/--min-internal/--max-internal`.
- `--optimize-objective` switches the optimization target (`total_return` or `excess_return`).

Export a trade‑off table without interactive selection and include it in the workbook (sheet: `SleeveTradeoffs`):

```bash
pa run \
   --config config/params_template.yml \
   --index data/sp500tr_fred_divyield.csv \
   --tradeoff-table \
   --tradeoff-top 10 \
   --tradeoff-sort risk_score \
   --output SleeveTradeoffs.xlsx
```

Tips
- `risk_score` is a simple composite: TE + BreachProb + |CVaR| (lower is better). You can sort by any column with `--tradeoff-sort`.
- For finer grids reduce `--sleeve-step`. The search auto‑caps evaluations to avoid exponential explosion.
- The optimizer uses a linearized surrogate of risk metrics; the final allocation is re‑evaluated with full simulations, and infeasible results trigger a grid fallback.
- Combine `--tradeoff-table` with `--packet` to include the results in the PPTX deck alongside the summary and charts.

## Financing schedule configuration

Set `financing_model` in your YAML to control margin requirement calculation:

- simple_proxy (default): margin = reference_sigma × volatility_multiple × total_fund_capital.
- schedule: read a CSV schedule and interpolate a multiplier at financing_term_months.

Required fields for schedule mode:

- financing_model: schedule
- financing_schedule_path: path/to/schedule.csv
- financing_term_months: 1.0  # choose the tenor for interpolation

CSV shape and rules:

- Columns: term (months), multiplier (positive)
- term must be non-negative, unique, and strictly increasing
- multiplier must be positive

Example: config/margin_schedule_template.csv is provided. If validation fails, the error message indicates which rule was violated (missing columns, non-monotonic terms, duplicates, negative term, or non-positive multiplier).
