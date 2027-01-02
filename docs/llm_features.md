# Streamlit LLM Features

Portable Alpha keeps dashboard LLM features optional and offline-safe by
default. The Results page can explain a run, compare the current run with a
previous run, and show LangSmith trace links when tracing is enabled. Required
tests use fake clients or heuristic fallbacks and must not call real LLM
providers.

The machine-readable boundary is available through:

```bash
pa describe
```

The descriptor declares the deterministic engine as offline and the LLM zone as
`gated-no-train`: disabled for proprietary data unless an authorized no-train
endpoint with redaction is explicitly configured. This descriptor is a static
declaration for tooling and backplane discovery; it does not enable provider
calls or enforce sandboxing by itself.

Before selecting **Explain Results**, **Compare Runs**, or **Preview** in
Config Chat, review the provider, model, endpoint, and LangSmith tracing state
shown in the panel. These settings can come from your environment, even when
the API key field is blank. For proprietary data, submit only after you have
verified that your organization authorizes the endpoint for no-train use and
that redaction is configured for both the provider request and any enabled
tracing.

## Install

Install the optional LLM extra before using provider-backed dashboard features:

```bash
python -m pip install -e ".[llm]"
```

The base package can still run the dashboard and tests without this extra. If a
provider package is missing, the Streamlit panels show an install prompt instead
of failing the page import.

## Configuration

Dashboard controls accept either a literal key or an environment-variable name.
Use environment variables for shared or repeated runs:

| Variable | Purpose |
| --- | --- |
| `PA_LLM_PROVIDER` | `openai`, `anthropic`, or `azure_openai`; defaults to `openai`. |
| `PA_LLM_MODEL` | Optional model override for the selected provider. |
| `PA_STREAMLIT_API_KEY` | Dashboard-specific provider key. |
| `OPENAI_API_KEY` | OpenAI fallback key. |
| `CLAUDE_API_STRANSKE` | Anthropic fallback key. |
| `PA_LLM_ORG` | Optional organization ID honored by OpenAI and Azure OpenAI. Anthropic ignores it safely and logs that unsupported setting without its value. |
| `PA_LLM_BASE_URL` | Azure OpenAI endpoint or custom OpenAI-compatible base URL. |
| `PA_LLM_API_VERSION` | Azure OpenAI API version. |
| `AZURE_OPENAI_API_VERSION` | Azure API-version fallback. |
| `LANGSMITH_API_KEY` | Enables LangSmith trace-link resolution. |
| `LANGSMITH_PROJECT` | Optional LangSmith project name. |
| `PAEM_LANGSMITH_FLEET_PATH` | Optional NDJSON output path for `langsmith-fleet/v1` dashboard records. |

Provider keys are masked before display, excluded from TXT/JSON exports, and
redacted from user-visible error messages. Do not log raw key values in tests,
Streamlit messages, or exported artifacts.

## LangSmith Fleet Records

Result explanations, run comparisons, and config patch assistance emit
dashboard-compatible `langsmith-fleet/v1` NDJSON records to
`artifacts/langsmith/langsmith-fleet.ndjson` by default. Records include
provider/model, trace ID or URL when available, run/scenario/config references,
seed, metric delta, dashboard surface, validation status, and error category.
Prompts, outputs, proprietary payloads, and config snapshots are represented by
SHA-256 hashes or artifact references rather than raw content.

Missing `LANGSMITH_API_KEY` is a clean local/CI path: the LangSmith SDK is not
required, model behavior is unchanged, and fleet records use `status="no_secret"`
so dashboard coverage gaps are visible without network calls.

## Reference Pack

Agent runs use the curated Trend reference pack declared in
`.github/reference_packs.json`. Workflows materialize it at
`.reference/trend_streamlit_llm/` during keepalive runs so agents can inspect
Trend's Streamlit LLM settings, comparison, tracing, and natural-language config
patterns without copying the entire Trend repository.

Validate the reference-pack contract before relying on it:

```bash
python scripts/reference_packs.py --format self-check
python -m pytest tests/test_reference_packs.py -q
```

The `.reference/` directory is runtime-only and must not be committed.

## Offline Checks

Use these checks after touching LLM dashboard helpers:

```bash
python -m pytest \
  tests/test_dashboard_llm_settings.py \
  tests/test_result_explain.py \
  tests/test_llm_compare_runs.py \
  tests/test_langsmith_fleet.py \
  tests/test_llm_prompts.py \
  tests/test_dashboard_explain_results.py \
  tests/test_dashboard_comparison_llm.py \
  tests/test_reference_packs.py \
  --no-cov
```

## Live Verification

Live provider verification is opt-in and must only run against an
org-authorized, no-train provider endpoint with redaction enabled. It uses the
bundled synthetic `data/sp500tr_fred_divyield.csv` fixture and must not be wired
into automated CI for the proprietary data zone.

Run the live smoke tests with an authorized OpenAI key:

```bash
PA_LLM_LIVE=1 PA_LLM_PROVIDER=openai OPENAI_API_KEY=... \
  python -m pytest tests/test_llm_live_smoke.py -m live_llm -v
```

Expected output (covering `test_explain_results_live`, `test_compare_runs_live`,
and `test_config_chat_live`):

```text
3 passed
```

Provider environment variables:

| Provider | Required variables |
| --- | --- |
| `openai` | `PA_LLM_LIVE=1`, `PA_LLM_PROVIDER=openai`, `OPENAI_API_KEY` |
| `anthropic` | `PA_LLM_LIVE=1`, `PA_LLM_PROVIDER=anthropic`, `CLAUDE_API_STRANSKE` |
| `azure_openai` | `PA_LLM_LIVE=1`, `PA_LLM_PROVIDER=azure_openai`, `PA_STREAMLIT_API_KEY`, `PA_LLM_BASE_URL`, and `PA_LLM_API_VERSION` or `AZURE_OPENAI_API_VERSION` |

The default `python -m pytest` path excludes `live_llm` tests with pytest
addopts, so the normal suite remains offline and key-free.

Provider credentials are isolated per selected provider in Explain, Compare, and Wizard Config Chat. Explain Results and Wizard Config Chat share the provider-scoped **LLM Settings** expander helper (`dashboard/components/llm_settings.py::render_llm_settings_expander`), with Config Chat using the `wizard_config_chat` prefix and rendering/forwarding Azure endpoint and API version inputs only when `azure_openai` is selected. Environment defaults are resolved when a request is made, without copying keys into widget state. Switching providers never reuses an unscoped credential; enter an explicit override for the selected provider if needed. `LANGSMITH_API_KEY` configures tracing only and cannot authorize a model request. Explain, Compare and Config Chat honor `PA_LLM_PROVIDER` on first use. When Config Chat falls back to offline heuristic parsing because `.[llm]` is missing, no API key is resolvable, or LLM client construction fails, the preview surfaces a distinct risk flag (`missing_extra`, `missing_key`, or `llm_unavailable`) and a visible notice without stringifying provider exceptions.

Explicit provider overrides are stored independently of transient widget state, so switching away and back restores each provider's own value without copying it to another provider.

Explain Results binds its session cache to a SHA-256 fingerprint of the summary values and manifest seed, run name, config hash, data-file identities and the CLI provenance fields included in the prompt. Replacing a workbook at the same path invalidates the old narrative when these inputs change; identical inputs reuse it. The displayed explanation and TXT/JSON downloads share the recorded input fingerprint.

### Invocation-bound trace references

Explain and Compare open named SDK `trace(...)` contexts around their actual
invocations. Results URLs and fleet IDs come from the yielded RunTree's `id`
and URL accessor. A request UUID is metadata only; it cannot manufacture a link.
Missing SDK/key, disabled tracing, or a context without a created run yields no
trace reference. A heuristic provider fallback without a created trace also has
no link. Existing fleet/payload schemas are unchanged.

The optional LLM extra pins `langsmith==0.18.3`; the core-only local environment
does not install it. The reviewed
[pinned SDK context contract](https://github.com/langchain-ai/langsmith-sdk/blob/v0.18.3/python/langsmith/run_helpers.py)
creates a RunTree and makes it the parent of nested traced invocations. Offline
compatibility tests use the installed SDK or an SDK double with network disabled:
they assert that Explain Results captures the created run's id and URL, that fleet
and payload references match, and that a fake retrieval client honors project
resolution, start time, and the captured run id. Those checks prove local
correlation only; they do not prove hosted trace persistence or that a dashboard
link is reachable. Authorized live retrieval (below) remains the separate proof
that LangSmith returns the same run id after the invocation completes.

```bash
python -m pytest tests/test_result_explain.py tests/test_llm_compare_runs.py tests/test_tracing.py tests/test_llm_tracing_noop.py tests/test_langsmith_fleet.py -q
```

Live link acceptance remains **UNKNOWN** until a separately authorized synthetic
invocation is retrieved with the same identity. With the reviewed optional SDK
and authorized tracing credentials already configured, opt in explicitly:

```bash
PAEM_LIVE_TRACE_ACCEPTANCE=1 PAEM_LIVE_TRACE_EVIDENCE=/absolute/path/trace-live-acceptance.json \
  python -m pytest tests/test_tracing.py -m live_llm -k authorized_synthetic_trace_live_retrieval -q
```

This opt-in writes a synthetic trace to LangSmith and makes one authenticated
retrieval. It invokes no model provider. The receipt records PASS only when the
retrieved ID equals the ID captured inside that invocation and its fleet/payload
references match; unavailable SDK/access/persistence produces UNKNOWN, never an
inferred live PASS. Routine CI excludes `live_llm` tests and requires no credentials.
