# Portable Alpha-Extension Model

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/stranske/Portable-Alpha-Extension-Model)
[![License](https://img.shields.io/github/license/stranske/Portable-Alpha-Extension-Model)](LICENSE)
[![Authors](https://img.shields.io/badge/authors-Portable%20Alpha%20Team-blue.svg)](pyproject.toml)

Portable Alpha + Active Extension Model Specification

Start here: Run the Dashboard Wizard (recommended)

Most users should begin with the interactive dashboard wizard. It guides you through loading data and running a scenario without touching the command line.

## Try It In Your Browser

The privacy-safe browser demo uses GitHub Codespaces. Click the Codespaces badge above and create a Codespace; the dashboard auto-starts on forwarded port 8501 and GitHub shows a forwarded-port notification. Open that forwarded URL and go to **Scenario Wizard**.

This path keeps the app and uploaded files inside the user's own Codespace. Do not deploy real proprietary index data to Streamlit Community Cloud, Hugging Face Spaces, or another public/shared SaaS host. If an external demo is ever used, it must be synthetic-data only.

The pure client-side WASM/stlite path is intentionally not claimed here: the base dependency surface includes `kaleido` for Plotly static export and `python-pptx` for board packs, both of which are not viable in Pyodide/stlite. The supported terminal-free path is therefore Codespace auto-start or an internal/on-prem host with equivalent data controls.

LLM panels are disabled by default and show the install/key prompt. Enabling them requires `.[llm]`, a provider key, and an org-authorized no-train endpoint.

Boot smoke gate used by PRs:

```bash
python -m streamlit run dashboard/app.py --server.headless=true --server.port=8501 --server.address=127.0.0.1 > streamlit.log 2>&1 &
dashboard_pid=$!
until curl --fail http://127.0.0.1:8501/_stcore/health; do sleep 1; done
kill "$dashboard_pid"
```

To see sample output, upload `data/sp500tr_fred_divyield.csv` in the wizard and run the bundled scenario flow.

Local terminal setup is still available for developers:

1. Setup (first time only)
  - `./dev.sh setup`
2. Launch the dashboard wizard
  - `./dev.sh dashboard`
  - Or: `python -m streamlit run dashboard/app.py --server.port=8501 --server.address=127.0.0.1`
3. In the app, open **Scenario Wizard** and follow the prompts to run and view results.

Wizard preview:

![Wizard landing](docs/images/wizard_landing.png)
![Wizard review](docs/images/wizard_review.png)

Advanced: CLI/YAML workflows

The command-line interface and YAML configurations remain fully supported for power users and automation. See the Advanced usage section below for details.

Below is a comprehensive description of the updated portable‑alpha + active‑extension model, ready to paste into a Markdown cell. Every section is clearly labeled, and all equations use LaTeX delimiters.

## Quick Start: Dashboard Wizard

The simplest way to explore the model is through the interactive dashboard wizard.

```bash
python -m streamlit run dashboard/app.py --server.port=8501 --server.address=127.0.0.1  # launches Streamlit on port 8501
```

1. Open the **Scenario Wizard** page.
2. Step through the guided prompts and click **Run** to view results.
3. Download the generated YAML if you'd like to reuse the scenario later.

## Advanced: CLI & YAML

Power users can work directly with YAML configuration files via the command-line interface:

```bash
pa run --config config/params_template.yml --index data/sp500tr_fred_divyield.csv
```
The index CSV should include a `Date` column and a monthly total return column named `Monthly_TR` (preferred) or `Return`; if neither exists, the loader uses the second column and emits a warning.

## Plain-English Primer

If you're new to the project, see the [primer](docs/primer.md) for simple definitions of terms like **active share**, **active return volatility (tracking error, TE)**, and **CVaR**.

## Model Limitations & Caveats

Read these before relying on any output. The same caveats are printed on a slide
in every generated board pack (see `pa_core/reporting/disclaimers.py`):

- By default, results are gross of fees and costs; configured `fee_schedule` entries report matching sleeves net of those fees.
- Total excludes Base (overlay semantics): a Base-only fund shows Total = 0.
- Monthly draws are i.i.d. — no volatility clustering is modelled.
- Regimes apply to single runs and parameter sweeps: when `regimes` and `regime_transition` are configured, single runs and every sweep grid point draw regime-switching returns.
- Financing `broadcast` reuses a single financing path across simulations.
- The model is forward-looking and has not been backtested.
- `risk_metrics` is advisory: it selects which metrics are reported, not how the simulation runs.
- `Scenario.sleeves` is currently unwired and does not affect simulation results.
- Legacy beta-sleeve financing costs are floored at zero; only `internal_pa_financing_*` supports negative financing as positive carry.
- `analysis_mode='single_with_sensitivity'` is for single-run CLI sensitivity, not parameter sweeps; use `--sensitivity` with a single scenario instead of routing it through the sweep engine.

## Optional LLM Features

The Results page includes optional LLM panels for run explanations and current-vs-previous comparisons. Install them with `python -m pip install -e ".[llm]"`, then configure provider keys with `PA_STREAMLIT_API_KEY`, `OPENAI_API_KEY`, or `CLAUDE_API_STRANSKE`; Azure OpenAI also needs endpoint/version settings such as `PA_LLM_BASE_URL`, `PA_LLM_API_VERSION`, or `AZURE_OPENAI_API_VERSION`. See [Streamlit LLM Features](docs/llm_features.md) for key handling, no-secret export expectations, LangSmith tracing, and the Trend reference pack used by agent runs.

## Development Setup

### 🚀 GitHub Codespaces (Recommended)

Click the "Open in GitHub Codespaces" badge above for an instant, fully-configured development environment. The environment will automatically:

- Set up Python virtual environment
- Install all dependencies
- Configure VS Code with optimal settings
- Enable debugging and testing
- Auto-start the dashboard and notify on forwarded port 8501

Once the Codespace loads, open the forwarded port 8501 URL and select **Scenario Wizard**. For CLI-only development, `./dev.sh dashboard` and `./dev.sh demo` remain available in the terminal.

### dev.sh helper script

For the fastest setup, use the development helper script:

```bash
# Initial setup (creates venv, installs dependencies)
./dev.sh setup

# Run tests
./dev.sh test

# Run full CI pipeline (lint + typecheck + test)
./dev.sh ci

# Run demo with sample data
./dev.sh demo

# Start interactive dashboard wizard
./dev.sh dashboard
```

### Alternative Setup Methods

**Using Make:**
```bash
make setup     # Setup environment
make test      # Run tests
make ci        # Full CI pipeline
make demo      # Run demo
make dashboard # Start dashboard
```

**Manual Setup:**
```bash
./setup.sh     # Original setup script
```

### GitHub Token Permissions

Workflows such as `codex-auto-debug` require authentication via a personal access token (CODEX_PAT) or the built-in `GITHUB_TOKEN`.
The token must allow:

- contents: write
- pull-requests: write
- issues: write
- actions: read
- checks: write

Store a PAT with these scopes as the `CODEX_PAT` repository secret, or ensure the provided `GITHUB_TOKEN` is granted equivalent permissions.

### VS Code Integration

This project includes comprehensive VS Code configuration:

- **Tasks**: Use `Ctrl+Shift+P` → "Tasks: Run Task" for common operations
- **Debugging**: Pre-configured launch configurations for CLI, dashboard, and tests
- **Testing**: Integrated pytest discovery and execution
- **Linting**: Automatic ruff linting on save
- **Extensions**: Recommended extensions will be suggested on first open

## Optional Dependencies & Exports

### Packaging

Create a portable Windows archive of the project:

```bash
pa-make-zip --output portable_windows.zip
# Windows: include the embeddable Python runtime and launchers
pa-make-zip --with-python --python-version 3.14.10 --output portable_windows.zip
# or using Make
make portable-zip
```

Console scripts are `pa`, `pa-dashboard`, `pa-make-zip`, and `pa-create-launchers`.

See `docs/PORTABLE_ZIP_GUIDE.md` for details, including bundling the Windows embeddable Python runtime.

Generate Windows `.bat` and macOS `.command` launchers for the console scripts:

```bash
pa-create-launchers pa-dashboard pa
# or using Make
make launchers
```

## Setup

Run the setup script to create a Python virtual environment and install dependencies
(including **Streamlit** for the dashboard and **Kaleido** for static exports):

```bash
./setup.sh
```

Execute this once before running any notebooks or other scripts. Then prefer the dashboard wizard to run your first scenario.

### Exports

Static PNG/PDF/PPTX exports use the [Kaleido](https://github.com/plotly/Kaleido)
renderer by default:

```bash
pip install kaleido
```

Kaleido v1+ requires a local Chrome/Chromium install. If you don't have it yet:

```bash
sudo apt-get install -y chromium-browser
```

Advanced usage (CLI/YAML)

If you prefer the command line, use ``pa run`` for analysis modes, export
options and dashboard integration:

The CLI currently supports only the NumPy backend; cupy/GPU acceleration is not available.
If you set `backend: cupy` in a config file or pass `--backend cupy`, the run fails with a
validation error, so do not assume GPU acceleration is available.

```bash
pa run --config config/params_template.yml --index data/sp500tr_fred_divyield.csv \
  --mode returns

# optional pivot-style output
pa run --config config/params_template.yml --index data/sp500tr_fred_divyield.csv --pivot

# launch dashboard alongside a run and export images
pa run --config config/params_template.yml --index data/sp500tr_fred_divyield.csv \
  --dashboard --png --alt-text "Risk-return chart"
```

Structured logging: add `--log-json` to write JSONL to `runs/<timestamp>/run.log`. The manifest (`manifest.json`) records the selected backend and the log path for reproducibility:

```bash
pa run --config config/params_template.yml --index data/sp500tr_fred_divyield.csv --log-json
```

Legacy CSV parameter files can be converted for this release with:

```bash
pa convert old_parameters.csv params.yml
# or, from a checkout without installing the console script:
python -m pa_core.pa convert old_parameters.csv params.yml
# legacy path entry (repo root on PYTHONPATH or run from repo root):
python pa_core/pa.py convert old_parameters.csv params.yml
```

This writes results to `Outputs.xlsx` in the current directory.

Sample configuration templates live in the `config/` directory. The `params_template.yml` file lists all
supported fields (including mandatory `ShortfallProb`) and specifies an `analysis_mode` value of `returns`, `capital`,
`alpha_shares` or `vol_mult`. The CLI refuses to run if this field is missing. Copy one of these files to start your own runs.

### Config validation

The helper `pa_core.config.load_config` validates that your
`risk_metrics` list includes all required entries. Missing metrics
such as `ShortfallProb` trigger a `ConfigError` during loading.

> **Warning**
> Large values for `N_SIMULATIONS` or using a very small `External step size (%)` drastically increase runtime. For quick tests, try `N_SIMULATIONS=100` and `External step size (%)=5`.

### Return distribution trade-offs

- `normal` + `gaussian` copula is the fastest baseline and matches historical mean/vol assumptions.
- `student_t` adds heavier tails (more extreme CVaR) and extra random draws, so expect longer runtimes.
- `t` copula adds tail dependence across sleeves; combine with `student_t` for joint tail events.
- Lower `return_t_df` increases tail thickness; keep `return_t_df > 2` for finite variance.

### Monte Carlo precision diagnostics

The summary table reports sampling-noise diagnostics for CVaR so board outputs do not
look more precise than the simulation count supports:

- `monthly_CVaR_SE` and `terminal_CVaR_SE` estimate the standard error of the
  lower-tail mean. They report `NaN` when fewer than two strict tail
  observations are available, rather than implying zero sampling error.
- `monthly_CVaR_CI95_*` and `terminal_CVaR_CI95_*` provide normal-approximation
  95% intervals around the reported CVaR values.
- `terminal_CVaR_HalfSampleDelta` compares terminal CVaR from the first half of
  paths with the full sample as a lightweight convergence-vs-N diagnostic.

These columns measure Monte Carlo precision only. They do not include model risk,
parameter uncertainty, regime misspecification, or fee/capacity uncertainty.

## Development

### Testing

Use Python 3.13 or newer and Git. The `dev` extra installs the test tools and the
shared `app-baseline-kit` package used by the baseline suite. `./dev.sh setup`,
`./setup.sh`, and `make setup` create `.venv` and install this extra. If your
environment is already active, run `make install-dev` or install the extra directly.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest --collect-only -q tests/baseline/
```

```bash
# Run all tests
./dev.sh test

# Run with coverage
make test-cov

# Run specific test file
python -m pytest tests/test_agents.py -v
```

### Code Quality

```bash
# Linting
./dev.sh lint

# Type checking
./dev.sh typecheck

# Format code
make format

# Security check
make security
```

### Documentation

Generate documentation:
```bash
make docs
```

View at `docs/_build/html/index.html`

### Screenshot capture (optional)

To regenerate the wizard screenshots headlessly:

```bash
pip install playwright
playwright install chromium
make capture
```

Images will be saved under `docs/images/`.

### Optional dependencies

Some features require optional packages:

- Parquet export/import: install the `parquet` extra to enable pandas.read_parquet/write_parquet via pyarrow. When pyarrow is
  missing the dashboard falls back to a CSV summary if available.

Install examples:

```bash
# Core install (runtime deps include PyYAML>=6)
pip install .

# With Parquet support
pip install .[parquet]
```

If `pyarrow` is not installed, the dashboard and CLI skip Parquet operations gracefully. The exporter writes a CSV alongside the
Parquet file so the dashboard remains usable.

### Python version requirement and packaging

This project requires Python 3.12 or newer, as declared in `pyproject.toml`. Packaging is unified there (PEP 621); no legacy `setup.py` is required. The clean-venv console-script and installed-wheel tests build from separate temporary copies of the package source so parallel test workers cannot interfere through setuptools' `build/` directory.

## Financing schedule (configurable) ⚙️

You can choose how margin requirements are computed via `financing_model`:

- simple_proxy (default): margin = reference_sigma × volatility_multiple × total_capital
- schedule: interpolate from a broker-provided CSV schedule

When using the schedule model, add these fields to your YAML config:

- financing_model: "schedule"
- financing_schedule_path: path to a CSV with columns term,multiplier
- financing_term_months: the term (in months) at which to interpolate the multiplier

CSV requirements for the schedule:

- Columns: term (months), multiplier (positive)
- Terms must be non-negative, unique, and strictly increasing
- Multipliers must be positive

An example template is provided at `config/margin_schedule_template.csv`.

YAML snippet:

```yaml
financing_model: schedule  # or simple_proxy
financing_schedule_path: config/margin_schedule_template.csv
financing_term_months: 3.0
reference_sigma: 0.01
volatility_multiple: 3.0  # only used for simple_proxy
```

Validation: the loader enforces the CSV shape and monotonic terms; errors list the exact rule violated. The Scenario Wizard page reads these fields and passes them to validators.

## 1. Purpose and High-Level Overview
Goal:
Construct a Monte Carlo framework that allocates a fixed pool of capital (e.g. $1 b) across three “sleeves” (Internal, External Portable-Alpha, and Active Extension), simulates joint returns on Index, In-House α, Extension α, and External PA α, and then reports portfolio metrics (annual return, volatility, VaR, tracking error, breach probability).

Key innovations vs. a simpler portable-alpha model:

Separate “reference period” used to compute index volatility σₙ, which in turn determines the cash/margin needed to synthetically hold 1:1 index exposure.
Three explicit buckets whose dollar-amounts sum to $ 1 b, avoiding any double-counting of β + α exposures.
Active Extension bucket that can be “150/50” or “170/70” long/short, specified by an “Active share (%)” input. By default, we assume 150/50 (i.e. Active share = 50 %) unless the user overrides.
Everything ultimately flows into a set of formulas—one per bucket—that map monthly draws of [ (r_{\beta},,r_{H},,r_{E},,r_{M}) \quad\text{and}\quad f_t ] into portfolio returns.

2. Core Assumptions and Variables
Index (β) returns

We load a historical time series of monthly total returns on the S&P 500 TR (or whichever index) from a CSV.
We partition that series into:
A reference window (e.g. 2010 – 2014) used to compute “reference volatility” σₙ.
An analysis window (e.g. 2015 – 2020) used to compute the actual mean (μₙ) and volatility (σₙ) that drive our Monte Carlo draws.
Unit conventions:
All simulation parameters are stored and consumed in monthly units. Annual inputs from YAML are converted once at config load using:
mean_month = mean_annual / 12 (or geometric: (1 + mean_annual)^(1/12) − 1),
vol_month = vol_annual / √12,
cov_month = cov_annual / 12.
Financing inputs are already monthly and are not rescaled.
Three α-streams (simulated jointly with β)

In-House α (
):
Mean = μ_H (monthly, converted at config load if provided annually)
Vol = σ_H (monthly, converted at config load if provided annually)
Correlation ρ_{β,H} with β.
Extension α (
):
Mean = μ_E (monthly, converted at config load if provided annually)
Vol = σ_E (monthly, converted at config load if provided annually)
Correlation ρ_{β,E} with β.
External PA α (
):
Mean = μ_M (monthly, converted at config load if provided annually)
Vol = σ_M (monthly, converted at config load if provided annually)
Correlation ρ_{β,M} with β.
Financing spread (
)

A month-by-month random draw around a drift (financing_mean_month) with vol (financing_vol_month) and occasional jumps of size (spike_factor × financing_vol_month), happening with probability spike_prob.
In each month, any bucket that holds ((r_{\beta} − f_t)) is charged that financing cost.
Total fund capital (in millions, default = 1000)

We allocate exactly $ 1 b across three buckets (plus any residual “cash-leftover” after margin).
Standard-deviation multiple (sd_of_vol_mult, default = 3)

“To hold ₙ
 1 b.”
That cash is the internal beta-backing or “margin cash,” needed for futures/swaps.
Three capital buckets (all in $ mm, must sum to 1000)

External PA capital (
)
Manager takes
 X m of index (β) and ((external_pa_alpha_frac × X m)) of α.
Default α fraction = 50 % ((\theta_{\mathrm{ExtPA}}=0.50)).
Active Extension capital (
)
Manager runs a long/short portfolio with Active share (S).
By default, “150/50” means (S=0.50) (i.e. 150 % long, 50 % short → net 100 %).
Internal PA capital (
)
Runs in-house α; the remainder of internal cash (beyond margin) is used here.
Internal beta backing (
) (computed, not user-entered)
[ W = \sigma_{\text{ref}} \times (\mathrm{sd_of_vol_mult}) \times 1000 \quad (\text{$ mm}). ]

That cash sits in reserve to back a $ 1 b index position via futures/swaps.
Because the external PA and active-extension managers each hold index exposure “inside” their
 Y m, you do not hold margin for that portion. You only hold (W) for the total $ 1 b.
3. Capital-Allocation Equations
Check:
[ X + Y + Z ;=; 1000 \quad(\text{$ mm}), ]
where

(X = \text{external_pa_capital},)
(Y = \text{active_ext_capital},)
(Z = \text{internal_pa_capital}.)
Margin (internal beta backing):
[ W = \sigma_{\text{ref}} \times (\mathrm{sd_of_vol_mult}) \times 1000 \quad (\text{$ mm}). ]

Internal cash leftover (runs In-House PA):
[ \text{internal_cash_leftover} = 1000 - W - Z \quad (\text{$ mm}). ]

If (W + Z > 1000), the capital structure is infeasible (you cannot hold margin + in-house PA + external buckets all on $ 1 b).
4. Return Equations
We simulate, for each month (t):

[ (r_{\beta,t},,r_{H,t},,r_{E,t},,r_{M,t}) ;\sim;\text{MVN}\bigl([\mu_{\beta},,\mu_H,,\mu_E,,\mu_M],,\Sigma\bigr), ] with

(\mu_{\beta} = \mu_{\text{idx}}) (monthly mean from analysis window),
(\mu_H = \mu_H^{(\text{monthly})}),
(\mu_E = \mu_E^{(\text{monthly})}),
(\mu_M = \mu_M^{(\text{monthly})}).
Covariance (\Sigma) built from:

(\sigma_{\beta} = \sigma_{\text{ref}}) (monthly vol from reference window),
(\sigma_H = \sigma_H^{(\text{monthly})}),
(\sigma_E = \sigma_E^{(\text{monthly})}),
(\sigma_M = \sigma_M^{(\text{monthly})}),
Pairwise correlations (\rho_{\beta,H},,\rho_{\beta,E},,\rho_{\beta,M},,\rho_{H,E},,\dots).
Additionally, each month we draw a financing cost: [ f_t = \text{financing_mean_month} + \varepsilon_t,\quad \varepsilon_t \sim \mathcal{N}\bigl(0,;(\text{financing_vol_month})^2\bigr), ] with probability (\text{spike_prob}) of a jump (=\text{spike_factor} \times \text{financing_vol_month}).

4.1. Base (All In-House) Strategy
[ R_{\text{Base},t} = ; (r_{\beta,t} - f_t),\times,w_{\beta_H} ;+; r_{H,t},\times,w_{\alpha_H}. ] By default, (w_{\beta_H} = 0.50) and (w_{\alpha_H} = 0.50).

4.2. External PA Strategy
Capital allocated: (X = \text{external_pa_capital}).
Manager buys X m of index (β) and allocates (\theta_{\mathrm{ExtPA}} = \text{external_pa_alpha_frac}) of that
 X m to α.
Return formula: [ R_{\text{ExtPA},t} = \underbrace{\frac{X}{1000}}{w{\beta}^{\text{ExtPA}}},(r_{\beta,t} - f_t) ;+;\underbrace{\tfrac{X}{1000} ,\times,\theta_{\mathrm{ExtPA}}}{w{\alpha}^{\text{ExtPA}}};(r_{M,t}). ]

If (\theta_{\mathrm{ExtPA}} = 0.50), then half of $ X m is alpha, half is index.
4.3. Active Extension Strategy
Capital allocated: (Y = \text{active_ext_capital}).
Manager runs a long/short portfolio with Active share (S = \frac{\text{active_share_percent}}{100}).
E.g. 150/50 → (S = 0.50).
170/70 → (S = 0.70).
Return formula: [ R_{\text{ActExt},t} = \underbrace{\frac{Y}{1000}}{w{\beta}^{\text{ActExt}}},(r_{\beta,t} - f_t) ;+;\underbrace{\frac{Y}{1000},\times,S}{w{\alpha}^{\text{ActExt}}};(r_{E,t}). ]

The manager’s long/short is embedded in (r_{E,t}).
4.4. Internal Margin & Internal PA
Because both external PA and active-extension managers hold their own index exposure, on your books you only need to hold margin for a single $ 1 b of index. That is: [ W = \sigma_{\text{ref}} \times (\mathrm{sd_of_vol_mult}) \times 1000 \quad (\text{$ mm}). ] Then you also decide to run (Z = \text{internal_pa_capital}) in-house PA:

Internal Beta (margin):
[ R_{\text{IntBet},t} = \Bigl(\tfrac{W}{1000}\Bigr),(r_{\beta,t} - f_t). ]
Internal PA alpha:
[ R_{\text{IntPA},t} = \Bigl(\tfrac{Z}{1000}\Bigr),(r_{H,t}). ]
Internal cash leftover:
[ \text{internal_cash_leftover} = 1000 - W - Z \quad (\text{if positive, earns 0}). ]
5. Putting It All Together in Simulation
Read user inputs (via load_parameters()):

Dates: start_date, end_date, ref_start_date, ref_end_date
Vol/risk: sd_of_vol_mult
Returns: financing_mean, financing_vol, μ_H, σ_H, μ_E, σ_E, μ_M, σ_M
Correlations: ρ_{β,H}, ρ_{β,E}, ρ_{β,M}, ρ_{H,E}, ρ_{H,M}, ρ_{E,M}
Capital buckets: external_pa_capital, external_pa_alpha_frac, active_ext_capital, active_share_percent, internal_pa_capital
Total fund capital (mm): default = 1000
Load index CSV → idx_full (monthly total returns).

Filter

idx_series = idx_full[ start_date : end_date ] → used for μ_β and σ_β.
idx_ref = idx_full[ ref_start_date : ref_end_date ] → used for σ_ref.
Compute
[ \mu_{\beta} = \mathrm{mean}(idx_series), \quad \sigma_{\beta} = \mathrm{std}(idx_series), \quad \sigma_{\text{ref}} = \mathrm{std}(idx_ref). ]

Margin-backing
[ W = \sigma_{\text{ref}} \times \mathrm{sd_of_vol_mult} \times 1000. ] If (W + Z > 1000), error. Else compute [ \text{internal_cash_leftover} = 1000 - W - Z. ]

Build covariance matrix (\Sigma) for ((r_{\beta}, r_H, r_E, r_M)) using
(\sigma_{\beta} = \sigma_{\text{ref}},; \sigma_H = \sigma_H^{(\text{monthly})},; \sigma_E = \sigma_E^{(\text{monthly})},; \sigma_M = \sigma_M^{(\text{monthly})},)
and correlations.

Monte Carlo draws:
For each of (N_{\text{SIMULATIONS}}) trials, simulate a (T=N_{\text{MONTHS}})-month path of (,(r_{\beta,t},,r_{H,t},,r_{E,t},,r_{M,t})) and financing (f_t).

Compute monthly returns for each bucket:

Base:
[ R_{\text{Base},t} = (r_{\beta,t} - f_t),w_{\beta_H} ;+; r_{H,t},w_{\alpha_H}. ]
External PA:
[ R_{\text{ExtPA},t} = \bigl(\tfrac{X}{1000}\bigr)(r_{\beta,t} - f_t) ;+; \bigl(\tfrac{X}{1000},\theta_{\mathrm{ExtPA}}\bigr)(r_{M,t}). ]
Active Extension:
[ R_{\text{ActExt},t} = \bigl(\tfrac{Y}{1000}\bigr)(r_{\beta,t} - f_t) ;+; \bigl(\tfrac{Y}{1000},S\bigr)(r_{E,t}). ]
Internal Beta:
[ R_{\text{IntBet},t} = \bigl(\tfrac{W}{1000}\bigr)(r_{\beta,t} - f_t). ]
Internal PA α:
[ R_{\text{IntPA},t} = \bigl(\tfrac{Z}{1000}\bigr)(r_{H,t}). ]
Note: We only report three portfolios—“Base,” “ExternalPA,” and “ActiveExt.” Each one compounds its own monthly returns for a 12-month horizon: [ R_{\text{bucket}}^{\text{(year)}} = \prod_{t=1}^{12} (1 + R_{\text{bucket},t}) - 1. ]

Compute performance metrics for each portfolio’s annual returns:

Ann Return = sample mean.
Ann Vol = sample standard deviation.
VaR 95% = 5th percentile.
Tracking Error = annualised standard deviation of (bucket_return − index_return).
Breach Probability = share of simulated months across all paths where ((r_{\text{bucket},t} < -,\mathrm{buffer_multiple}\times\sigma_{\beta})).
Export

Inputs sheet: all parameters (dates, vol caps, bucket sizes, α fractions, active share, σ_ref, W, internal cash leftover, etc.).
Summary sheet: metrics for “Base,” “ExternalPA,” and “ActiveExt.”
Raw returns sheets: monthly paths for each bucket (first simulation) so users can inspect breach months.
6. Input Parameters Summary
Below is a consolidated list of every input variable that must appear in the “friendly” CSV:

Date ranges

Start date → start_date (analysis window begin).
End date → end_date (analysis window end).
Reference start date → ref_start_date (for σ_ref).
Reference end date → ref_end_date (for σ_ref).
Financing parameters

Annual financing mean (%) → financing_mean_annual (default = 0.50 %).
Annual financing vol (%) → financing_vol_annual (default = 0.10 %).
Monthly spike probability → spike_prob (default = 2 %).
Spike size (σ × multiplier) → spike_factor (default = 2.25).
In-House PA parameters

In-House annual return (%) → mu_H (default = 4.00 %).
In-House annual vol (%) → sigma_H (default = 1.00 %).
In-House β → w_beta_H (default = 0.50).
In-House α → w_alpha_H (default = 0.50).
Extension α parameters

Alpha-Extension annual return (%) → mu_E (default = 5.00 %).
Alpha-Extension annual vol (%) → sigma_E (default = 2.00 %).
Active Extension capital (mm) → active_ext_capital (default = 0).
Active share (%) → active_share_percent (default = 50 % ⇒ a 150/50 program).
External PA α parameters

External annual return (%) → mu_M (default = 3.00 %).
External annual vol (%) → sigma_M (default = 2.00 %).
External PA capital (mm) → external_pa_capital (default = 0).
External PA α fraction (%) → external_pa_alpha_frac (default = 50 %).
Correlations

Corr index–In-House → rho_idx_H (default = 0.05).
Corr index–Alpha-Extension → rho_idx_E (default = 0.00).
Corr index–External → rho_idx_M (default = 0.00).
Corr In-House–Alpha-Extension → rho_H_E (default = 0.10).
Corr In-House–External → rho_H_M (default = 0.10).
Corr Alpha-Extension–External → rho_E_M (default = 0.00).
Capital & risk backing

Total fund capital (mm) → total_fund_capital (default = 1000).
Standard deviation multiple → sd_of_vol_mult (default = 3).
Internal PA capital (mm) → internal_pa_capital (default = 0).
Buffer multiple → buffer_multiple (default = 3).
Legacy/Optional

X grid (mm) → X_grid_list (list of X values).
External manager α fractions → EM_thetas_list.
7. Output Considerations
Inputs sheet (Excel):
List every single parameter, including:

Date windows (analysis and reference),
Financing parameters,
α-stream parameters,
Correlations,
Capital buckets (X, Y, Z),
SD multiple, margin backing (W), internal cash leftover,
Active share, etc.
Summary sheet (Excel):
For each portfolio (“Base,” “ExternalPA,” “ActiveExt”), show:

Annual Return (%),
Annual Volatility (%),
95 % VaR (%),
Tracking Error (%),
Breach Probability (%).
Raw returns sheets (Excel):
Monthly paths for each bucket (first simulation), so users can inspect “breach” months where (R_{t} < -(\text{buffer_multiple} × σ_{\beta})).

Console output:
A “human‐friendly” summary, e.g.:

For “ExternalPA (X = 300, 50 % α)”:
• Expected annual return: 10.2 %
• Annual volatility: 12.3 %
• 95 % VaR: −3.4 %
• Tracking error: 8.7 %
• Breach probability: 2.0 %.

8. Intuition Behind Key Pieces
Why a separate reference period?

If you measure index volatility over the same window you analyze (e.g. 2015–2020), you capture “current regime” vol. Often, managers prefer a longer/different window (e.g. 2010–2014) to gauge typical funding volatility. That reference σₙ, times a multiple (e.g. 3×), tells you how much cash to set aside to back $ 1 b of index exposure.
Why Active share as a percentage?

A “150/50” program has 150 % long and 50 % short = net 100 %. Its “active share” is reported as 50 %.
If you want “170/70,” then active share = 70 %.
The code converts “Active share (%)” to decimal (S). For a 150/50 program, the default is 50 % ((S = 0.50)).
Why each bucket’s formula ensures no double-counting

Whenever you give $ X m to External PA, that manager holds the index exposure on your behalf. You do not hold margin for that portion. Similarly, the Active Extension manager holds their own index.
On your books, you only need to hold margin for a single $ 1 b index. That is (W).
Once you hand
 Y m to active ext, both managers hold ((X + Y)) of index on your behalf. So your margin (W) backs the entire $ 1 b, not just the “leftover” portion.
9. Step-by-Step Implementation Checklist
Read and parse user parameters (dates, vols, α fractions, active share, capital buckets, etc.).

Load index CSV → idx_full.

Filter → idx_ref for σ_ref; idx_series for μ_β and σ_β.

Compute:
[ μ_β = \mathrm{mean}(idx_series), \quad σ_β = \mathrm{std}(idx_series), \quad σ_{\text{ref}} = \mathrm{std}(idx_ref). ]

Margin-backing:
[ W = σ_{\text{ref}} × (\mathrm{sd_of_vol_mult}) × 1000. ] Check (W + Z ≤ 1000). Compute leftover internal cash = (1000 - W - Z).

Build covariance matrix using ((σ_{\text{ref}},,σ_H/√{12},,σ_E/√{12},,σ_M/√{12})) plus correlations.

Monte Carlo draws:
For each of (N_{\mathrm{SIM}}) trials, simulate a path of length (T = N_{\mathrm{MONTHS}}) for ((r_{\beta,t},,r_{H,t},,r_{E,t},,r_{M,t})) and financing (f_t).

Compute monthly returns:

Base:
[ R_{\text{Base},t} = (r_{\beta,t} - f_t),w_{\beta_H} + r_{H,t},w_{\alpha_H}. ]
External PA:
[ R_{\text{ExtPA},t} = \Bigl(\tfrac{X}{1000}\Bigr)(r_{\beta,t} - f_t) ;+;\Bigl(\tfrac{X}{1000},\theta_{\mathrm{ExtPA}}\Bigr)(r_{M,t}). ]
Active Extension:
[ R_{\text{ActExt},t} = \Bigl(\tfrac{Y}{1000}\Bigr)(r_{\beta,t} - f_t) ;+;\Bigl(\tfrac{Y}{1000},S\Bigr)(r_{E,t}). ]
Internal Beta:
[ R_{\text{IntBet},t} = \Bigl(\tfrac{W}{1000}\Bigr)(r_{\beta,t} - f_t). ]
Internal PA α:
[ R_{\text{IntPA},t} = \Bigl(\tfrac{Z}{1000}\Bigr)(r_{H,t}). ]
Aggregate monthly → annual returns for “Base,” “ExternalPA,” “ActiveExt.”

Compute metrics:

Ann Return, Ann Vol, VaR 95, Tracking Error, Breach Probability.
Export Inputs, Summary, Raw returns to Excel + print narrative.
# Test update Thu Jul 17 07:08:01 UTC 2025

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
# Trigger keepalive
