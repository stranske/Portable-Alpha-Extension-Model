# Dashboard provider settings audit (#2370)

**Original #2370 inventory baseline:** inspected `e1070935532bf1afc2f32ac9853a36fdd8b70c99` on 2026-10-19 for Explain/Compare/resolver matrix freshness. That revision date does **not** state current Config Chat credential disposition.

**Config Chat disposition (current):** provider-scoped settings ([#2559](https://github.com/stranske/Portable-Alpha-Extension-Model/issues/2559), [#2564](https://github.com/stranske/Portable-Alpha-Extension-Model/pull/2564)) as of 2026-12-04. Pre-#2559 unscoped-key behavior is isolated under [Historical observation](#historical-observation-2026-10-19-pre-2559) in Config Chat evidence below; executable tests under [Current witness](#current-witness-executable-tests) are authoritative for today's behavior.

This is an offline construction/payload audit. No live model request, provider
account check, endpoint-compatibility claim, default-model change or production
repair is included. The executable matrix uses synthetic keys and denies DNS,
socket connections and synchronous/asynchronous HTTP sends.

## Complete bounded inventory

The inventory guard enumerates all direct dashboard calls to
`resolve_llm_provider_config`; there are three current entry points. Factory
construction for OpenAI, Anthropic and Azure OpenAI is in
`pa_core/llm/provider.py:create_llm`. Explain reaches it through
`pa_core/llm/result_explain.py`; Compare through `pa_core/llm/compare_runs.py`.

| Entry / consumer | Selector and key ownership | Endpoint / optional settings | Evidence and disposition |
| --- | --- | --- | --- |
| `dashboard/components/explain_results.py:render_explain_results_panel` | provider selector; provider-scoped typed/saved key; legacy unscoped key removed; shared resolver defaults | model override; resolver environment endpoint/version/org | Existing `test_provider_defaults_switches_and_secret_free_exports` executes the panel and real downstream config boundary with recording factory; includes OpenAI, Anthropic and explicit-key Azure switches. Source #2366 owns credential behavior. Offline construction supported below; no remote compatibility claim. |
| `dashboard/components/comparison_llm.py:render_comparison_llm_panel` | selector scoped by run; typed/saved key scoped by run AND provider; legacy run-only key removed | model scoped by run; Azure endpoint/version widgets scoped by run and passed only for Azure | Existing `test_comparison_provider_defaults_switches_and_secret_free_exports` plus `test_render_comparison_llm_panel_passes_azure_provider_config` and `test_comparison_panel_ignores_stale_azure_fields_for_openai`. Source #2366 owns credential behavior. Non-Azure stale Azure widget values are ignored. |
| `dashboard/pages/3_Scenario_Wizard.py:_build_config_chat_llm_invoke` | provider selector via `_render_config_chat_sidebar` / `render_llm_settings_expander` (`wizard_config_chat` prefix); provider-scoped typed key `f"{_CONFIG_CHAT_API_KEY_KEY}::{provider}"` read at invoke (per-provider `::{provider}::saved` owned by expander); legacy unscoped `_CONFIG_CHAT_API_KEY_KEY` popped before read | shared model override (`wizard_config_chat_model`); Azure endpoint/API version widgets passed only for `azure_openai`; otherwise shared resolver environment options | **Resolved** ([#2559](https://github.com/stranske/Portable-Alpha-Extension-Model/issues/2559), [#2564](https://github.com/stranske/Portable-Alpha-Extension-Model/pull/2564)). Executable witness: `tests/test_wizard_config_chat_flow.py` (`test_audit_reproduces_config_chat_unscoped_override_without_network`, `test_wizard_config_chat_apptest_provider_isolation_and_secret_free_outputs`, `test_config_chat_wizard_session_keys_match_llm_settings_contract`; registered in `docs/reports/provider-settings-audit-witness.json`) covers helper legacy-unscoped discard, session-key contract, widget-driven provider switching, and secret-free preview/history/fleet/YAML outputs. The current offline AppTest exercises the Wizard page while Live remote requests, browser operation, and live endpoints remain **unverified** (aligned with `docs/llm-credential-isolation-audit.md`). |
| `dashboard/components/llm_settings.py:resolve_llm_provider_config` | explicit key/name → explicit `PA_STREAMLIT_API_KEY` override → OpenAI or Anthropic provider-specific key | provider-specific packaging below | Executed resolver and real SDK constructor matrix, tracing-only refusal and repeated OpenAI/Anthropic/OpenAI switch test. |

The global `PA_STREAMLIT_API_KEY` is an explicit shared override by the current
resolver contract; it is distinct from provider-specific automatic defaults.
Azure intentionally has no automatic `AZURE_OPENAI_API_KEY` fallback in this
dashboard. It needs an explicit key/shared override plus endpoint and API
version. Lack of automatic Azure fallback is intentional, not a missing-key
compatibility PASS. Optional model strings and global endpoint overrides can
still be inappropriate for a remote provider; local construction cannot decide
that. Config Chat keeps one shared model widget across provider switches; offline
tests prove credential isolation per provider, not that a chosen model string is
valid for every remote endpoint.

## Supported provider settings matrix

`test_audit_provider_options_reach_real_offline_constructor` resolves the real
config and constructs the installed real SDK client for every row, while all
network paths are denied. This proves local accepted constructor shape and
key/option routing, not a successful remote request or billing authorization.

| Provider | Credentials | Endpoint and API version | Organization | Evidence classification |
| --- | --- | --- | --- | --- |
| OpenAI | explicit synthetic key → `ChatOpenAI.openai_api_key` | `base_url` → `openai_api_base` | retained as `openai_organization` | Executed local real SDK constructor, zero network attempts |
| Anthropic | explicit synthetic key → `ChatAnthropic.anthropic_api_key` | `base_url` → `anthropic_api_url`; Azure API version not forwarded | omitted; not in emitted client kwargs/model kwargs | Executed local real SDK constructor, zero network attempts |
| Azure OpenAI | explicit synthetic key → `AzureChatOpenAI.openai_api_key` | endpoint and API version in required credentials; no duplicate generic `base_url` | retained as `openai_organization` | Executed local real SDK constructor, zero network attempts |

Tracing-only credentials refuse all three providers before construction and do
not appear in errors. Resolver switching has no sticky provider key. Existing
missing-endpoint/version tests retain safe Azure refusal evidence. Existing
panel switch/export tests supply UI-boundary evidence for Explain/Compare;
the constructor matrix alone is not represented as full UI coverage; Config Chat
UI/provider switching is covered by the Wizard flow tests named above.

## Known ownership and remaining work

- F30 / [#2366](https://github.com/stranske/Portable-Alpha-Extension-Model/issues/2366):
  selected-provider credentials, provider-scoped Explain/Compare state and
  tracing separation. Current working controls are retained, not re-fixed.
- F32 / [#2368](https://github.com/stranske/Portable-Alpha-Extension-Model/issues/2368):
  unsupported Anthropic organization payload and supported provider options.
  Current resolver strips Anthropic organization; real SDK matrix verifies it.
- Prior credential audit [#2365](https://github.com/stranske/Portable-Alpha-Extension-Model/issues/2365):
  owned the historical Config Chat unscoped-key path (pre-#2559). Provider-scoped
  Config Chat settings are **resolved** in #2559/#2564; residual log/fleet/export
  and exception-metadata boundaries stay in `docs/llm-credential-isolation-audit.md`.
- **Historical:** This #2370 delivery adds the finite option/provider matrix and inventory
  freshness guard. No additional unowned instance was established. Additional
  discoveries require a scoped proposal/human decision before issue filing or
  production repairs, per the source acceptance boundary.

## Config Chat isolation evidence

### Current disposition (2026-12-04, post-#2564)

Provider-scoped typed/saved API keys (`wizard_config_chat_api_key::{provider}`), legacy unscoped `wizard_config_chat_api_key` discarded before read, Azure endpoint/API version widgets only for `azure_openai`, and widget-driven provider switching are **current** behavior per #2559/#2564. The inventory row above and the executable witness tests below describe this disposition only; they do not restate the pre-#2559 finding.

### Historical observation (2026-10-19, pre-#2559)

`docs/reports/provider-settings-audit-witness.json` captured the then-current helper
at `e107093` and recorded `same_unscoped_override_reused: true` when a single
unscoped `wizard_config_chat_api_key` session value was reused after switching
from OpenAI to Anthropic. That disposition is **superseded**; it is retained only
as a dated artifact, not as current behavior.

### Current witness (executable tests)

Provider-scoped typed/saved keys and legacy unscoped cleanup are exercised by:

- `tests/test_wizard_config_chat_flow.py::test_audit_reproduces_config_chat_unscoped_override_without_network` — direct `_build_config_chat_llm_invoke` probes discard legacy unscoped keys, isolate provider-scoped credentials across OpenAI/Anthropic switches, use recording `create_llm`, and deny network via `socket_connect_guard`
- `tests/test_wizard_config_chat_flow.py::test_wizard_config_chat_apptest_provider_isolation_and_secret_free_outputs` — offline Wizard `AppTest` across OpenAI, Anthropic, and Azure widget paths with secret-free preview, history, fleet NDJSON, and YAML download outputs
- `tests/test_wizard_config_chat_flow.py::test_config_chat_wizard_session_keys_match_llm_settings_contract` — asserts `wizard_config_chat_*` session keys match `render_llm_settings_expander`, including typed/saved `wizard_config_chat_api_key::{provider}` and `::{provider}::saved` slots, and that `_build_config_chat_llm_invoke` drops the legacy unscoped api key before read

Focused command (record results in the PR):

`pytest -q tests/test_wizard_config_chat_flow.py -m "not slow" --cov=dashboard.components.llm_settings --cov=dashboard.components.config_chat --cov-report=term-missing`

**Recorded focused result (2026-12-09, `cursor/issue-2570`):** 23 passed (`-m "not slow"`); coverage `dashboard/components/config_chat.py` 90%, `dashboard/components/llm_settings.py` 83%, combined 86%. Deliberate-break checks for Config Chat isolation remain in `test_config_chat_missing_extra_same_fixture_deliberate_break_readback` and the Preview payload-key regression noted on `test_config_chat_real_page_preview_apply_revert`.

### Remaining live endpoint behavior (unverified locally)

Cross-reference `docs/llm-credential-isolation-audit.md` inventory rows for
Config Chat invocation error → heuristic fallback and patch metadata;
provider/model metadata → FleetContext → record file (proposal B telemetry
boundary); and LANGSMITH_API_KEY → tracing context/SDK → remote trace reference.
Those rows and this section are mutually authoritative for residual boundaries.

**Verified offline only** ([#2564](https://github.com/stranske/Portable-Alpha-Extension-Model/pull/2564),
witness tests in [Current witness](#current-witness-executable-tests)): provider-scoped
typed/saved keys, legacy unscoped discard, widget-driven OpenAI/Anthropic/Azure
switching, recording `create_llm` construction under `socket_connect_guard`, and
secret-free preview/history/fleet NDJSON/YAML download outputs. That evidence is
not live endpoint acceptance.

Local evidence does **not** verify: live remote model requests or successful
remote responses; endpoint compatibility across provider accounts; malicious
exception attributes or successful model echoes in fallback paths;
LangSmith/trace URL contents; third-party SDK logging or request interception;
trace payloads or remote retention; fleet-record failure paths with
`exc_info=True` (proposal B); or browser operation. Those boundaries sit outside
this offline matrix. Config Chat does not prove that a shared model override or
resolver environment endpoint is accepted by a live provider account. Residual
boundaries match the named `#2365` inventory dispositions in
`docs/llm-credential-isolation-audit.md` and are not re-audited here.

## Validation and its limits

Required command: `python -m pytest tests/test_dashboard_llm_settings.py -q`
(with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and owner-default Anaconda Python in
this worktree). The focused entry-point validation additionally runs
`tests/test_dashboard_explain_results.py`, `tests/test_dashboard_comparison_llm.py`
and `tests/test_llm_provider_missing_keys.py`. Final counts/results are recorded
in the PR body and run receipt.

Actual mutation controls change only `dashboard/components/llm_settings.py`
temporarily: allowing Anthropic organization makes the new option-contract
assertion fail; restoring the exact bytes passes. Reintroducing tracing-key
fallback makes all three tracing-only refusal cases fail; exact restoration
passes. Initial test drafting used the wrong Anthropic model attribute name;
that harness error was corrected, and is not claimed as a useful RED proof.

No workflow, model default, credential, provider implementation or production
module is changed. Remote API behavior, account access, UI browser operation,
full Config Chat page execution and endpoint semantics remain unverified.


Final local results: the required unfiltered settings suite collected and passed
81 tests; the settings/panel/provider-key combined suite collected and passed
129 tests in 16.14 seconds, without marker exclusions. Organization mutation:
1 expected contract assertion failure → exact restore 1 PASS. Tracing fallback
mutation: 3 expected refusal failures → exact restore 3 PASS. Black100, Ruff and
diff checks pass. Installed constructor versions are retained separately in
`provider-settings-sdk-versions.json`. These are local observed results, not
current-head hosted CI, review closure, merge or live endpoint acceptance.


## Optional-extra and pinned-runtime review recovery

The real-constructor cases now use `pytest.importorskip` for their provider SDK
and HTTPX. Base/development installations without `.[llm]` skip exactly those
three matrix rows; resolver, inventory, credential and payload tests still run.
A controlled missing-provider import run of the complete settings suite passed
78 and skipped 3. A skip is explicitly not a real-constructor compatibility PASS.

Initial SDK evidence above used older locally installed provider versions and
is superseded for supported-runtime constructor claims. The final run used a
clean Anaconda-derived virtual environment without system-site-packages and
installed the complete repository `requirements.lock`. The retained version
receipt records `langchain-openai==1.4.1`, `langchain-anthropic==1.5.3`,
`langchain-core==1.5.3`, `openai==2.48.0`, `anthropic==0.120.0`, and the lock
file SHA-256. `pip check` reports no broken requirements. The final pinned
settings/panel/provider-key suite passed all 129, with zero skips, in 21.64s.
The required unfiltered settings command is also rerun separately on that
interpreter. This establishes the constructor matrix for the repository pins.

Actual CI job `118258616727` stopped before pytest: the dependency verifier
reported a newly undeclared direct `httpx` test import. The test now obtains it
through the explicit optional-extra guard. The exact failing command,
`python scripts/sync_test_dependencies.py --verify`, passes without changing
project dependencies, lock files, synced scripts or workflow gates. The clean
venv is test-only; no shared interpreter or launcher setting was changed.
