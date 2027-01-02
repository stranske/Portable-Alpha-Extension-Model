"""Tests for dashboard-safe LangSmith fleet records."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from pa_core.llm.compare_runs import compare_runs
from pa_core.llm.config_patch_chain import run_config_patch_chain
from pa_core.llm.langsmith_fleet import (
    FLEET_GITHUB_ISSUE,
    FLEET_REPO,
    FLEET_SCHEMA,
    FLEET_SURFACE,
    FleetContext,
    append_fleet_records,
    build_fleet_record,
    config_fingerprint,
    hash_reference,
)
from pa_core.llm.result_explain import explain_results_details


def test_build_fleet_record_hashes_domain_metadata() -> None:
    record = build_fleet_record(
        FleetContext(
            operation="result-explanation",
            run_id="run-1",
            scenario_id="scenario-a",
            provider="openai",
            model="gpt-test",
            status="success",
            config_hash=config_fingerprint({"seed": 7, "weights": {"alpha": 0.2}}),
            seed=7,
            metric_delta=0.05,
            dashboard_surface="results-details",
            prompt_hash=hash_reference("prompt text"),
            output_hash=hash_reference("output text"),
        )
    )

    assert record["schema_version"] == FLEET_SCHEMA
    assert record["repo"] == FLEET_REPO
    assert record["surface"] == FLEET_SURFACE
    assert record["run_id"] == "run-1"
    assert record["github_issue"] == FLEET_GITHUB_ISSUE
    assert "recorded_at" in record
    assert "schema" not in record
    assert "generated_at" not in record
    assert record["provider"] == "openai"
    assert record["domain"]["operation"] == "result-explanation"
    assert record["domain"]["scenario_id"] == "scenario-a"
    assert record["domain"]["config_hash"] == config_fingerprint(
        {"seed": 7, "weights": {"alpha": 0.2}}
    )
    assert record["domain"]["seed"] == 7
    assert record["domain"]["metric_delta"] == 0.05
    assert "prompt text" not in json.dumps(record)
    assert "output text" not in json.dumps(record)


@pytest.mark.parametrize(
    ("context", "expected_delta"),
    [
        pytest.param(
            FleetContext(operation="config-patch", status="no_secret"),
            0.0,
            id="sparse-config-chat",
        ),
        pytest.param(
            FleetContext(
                operation="run-comparison", metric_delta=0.0, validation_status="generated"
            ),
            0.0,
            id="unchanged-comparison",
        ),
        pytest.param(
            FleetContext(
                operation="run-comparison", status="withheld", validation_status="withheld"
            ),
            None,
            id="withheld-comparison",
        ),
        pytest.param(
            FleetContext(
                operation="result-explanation", status="no_secret", validation_status="withheld"
            ),
            None,
            id="withheld-explanation-no-secret",
        ),
    ],
)
def test_build_fleet_record_contains_required_contract_fields(
    context: FleetContext, expected_delta: float | None
) -> None:
    record = build_fleet_record(context)

    assert record["schema_version"] == "langsmith-fleet/v1"
    assert record["surface"] == "scenario-analysis"
    assert record["run_id"]
    assert record["github_issue"] == "stranske/Portable-Alpha-Extension-Model#1802"
    domain = record["domain"]
    assert {"scenario_id", "config_hash", "seed", "metric_delta"}.issubset(domain)
    assert domain["scenario_id"]
    assert domain["config_hash"]
    assert domain["seed"] == "unknown"
    assert domain.get("validation_status") == context.validation_status
    assert domain["metric_delta"] == expected_delta
    assert type(domain["metric_delta"]) is type(expected_delta)


def test_append_fleet_records_retains_recent_records(tmp_path) -> None:
    path = tmp_path / "fleet.ndjson"
    records = [
        build_fleet_record(FleetContext(operation=f"op-{index}", status="success"))
        for index in range(3)
    ]

    append_fleet_records(records, path=path, max_records=2)

    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["operation"] == "op-1"
    assert json.loads(lines[1])["operation"] == "op-2"


def test_append_fleet_records_filters_legacy_schema_lines(tmp_path) -> None:
    path = tmp_path / "fleet.ndjson"
    legacy_record = {
        "schema": "paem-langsmith-fleet/v0",
        "repo": FLEET_REPO,
        "generated_at": "2026-05-30T00:00:00Z",
        "operation": "scenario-run",
    }
    current_record = build_fleet_record(
        FleetContext(operation="scenario-run", run_id="current-run")
    )
    path.write_text(
        "\n".join(
            [
                json.dumps(legacy_record, sort_keys=True),
                json.dumps(current_record, sort_keys=True),
                "{not-json",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    append_fleet_records(
        [build_fleet_record(FleetContext(operation="config-patch", run_id="new-run"))],
        path=path,
        max_records=10,
    )

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [record["run_id"] for record in lines] == ["current-run", "new-run"]
    assert all(record["schema_version"] == FLEET_SCHEMA for record in lines)


def test_config_patch_chain_emits_no_secret_fleet_record(monkeypatch, tmp_path) -> None:
    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))

    result = run_config_patch_chain(
        current_config={"n_simulations": 1000, "seed": 42},
        instruction="increase simulations",
        provider_name="openai",
        model_name="gpt-test",
        invoke_llm=lambda _prompt: {
            "patch": {"set": {"n_simulations": 5000}},
            "summary": "Updated n_simulations.",
            "risk_flags": [],
        },
    )

    assert result.status == "accepted"
    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["status"] == "no_secret"
    assert record["operation"] == "config-patch"
    assert record["domain"]["validation_status"] == "accepted"
    assert "increase simulations" not in json.dumps(record)


def test_config_patch_chain_records_parse_failures_to_ndjson(monkeypatch, tmp_path) -> None:
    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_enabled", lambda: False)
    instruction = "increase simulations"

    with pytest.raises(ValueError):
        run_config_patch_chain(
            current_config={"n_simulations": 1000, "seed": 42},
            instruction=instruction,
            provider_name="openai",
            model_name="gpt-test",
            invoke_llm=lambda _prompt: "",
        )

    lines = [line for line in fleet_path.read_text().splitlines() if line]
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["schema_version"] == FLEET_SCHEMA
    assert record["operation"] == "config-patch"
    assert record["status"] == "no_secret"
    assert record["domain"]["validation_status"] == "failed"
    assert record["domain"]["error_category"] == "ValueError"
    assert record["domain"].get("output_hash") is None
    assert "domain" in record and isinstance(record["domain"], dict)
    dumped = json.dumps(record)
    assert instruction not in dumped
    assert "chain output must be" not in dumped


def test_config_patch_chain_records_llm_failures_before_reraising(monkeypatch, tmp_path) -> None:
    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_enabled", lambda: False)

    def fail_llm(_prompt: str) -> str:
        raise TimeoutError("provider timed out")

    with pytest.raises(TimeoutError):
        run_config_patch_chain(
            current_config={"n_simulations": 1000, "seed": 42},
            instruction="increase simulations",
            provider_name="openai",
            model_name="gpt-test",
            invoke_llm=fail_llm,
        )

    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["status"] == "error"
    assert record["operation"] == "config-patch"
    assert record["domain"]["error_category"] == "TimeoutError"
    assert record["domain"]["validation_status"] == "failed"
    assert "increase simulations" not in json.dumps(record)


def test_result_explain_emits_no_secret_record(monkeypatch, tmp_path) -> None:
    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))

    text, trace_url, payload = explain_results_details(
        pd.DataFrame(
            {
                "monthly_TE": [0.02, 0.03],
                "stress_delta": [0.01, -0.04],
                "Agent": ["A", "B"],
            }
        ),
        {"run_name": "demo-run", "seed": 123},
    )

    assert "LLM configuration is required" in text
    assert trace_url is None
    assert payload["trace_url"] is None
    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["status"] == "no_secret"
    assert record["operation"] == "result-explanation"
    assert record["domain"]["run_id"] == "demo-run"
    assert record["domain"]["metric_delta"] == -0.015
    assert "artifact_ref" not in record["domain"]


def test_compare_runs_emits_fallback_record(monkeypatch, tmp_path) -> None:
    fleet_path = tmp_path / "fleet.ndjson"
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.03]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest = tmp_path / "prior.json"
    prior_manifest.write_text(json.dumps({"seed": 1, "cli_args": {"output": str(prior_output)}}))
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    monkeypatch.setattr(
        "pa_core.llm.compare_runs._invoke_comparison_llm",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("provider down")),
    )

    text, trace_url, payload = compare_runs(
        current_summary=pd.DataFrame(
            {"Agent": ["Total"], "monthly_TE": [0.04], "monthly_CVaR": [-0.02]}
        ),
        current_manifest={"previous_run": str(prior_manifest), "seed": 2},
        questions="What changed?",
        provider_name="openai",
        model_name="gpt-test",
    )

    assert "Run-to-run comparison summary" in text
    assert trace_url is None
    assert payload.prior_manifest_path == str(prior_manifest)
    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["status"] == "no_secret"
    assert record["operation"] == "run-comparison"
    assert record["domain"]["metric_delta"] == 0.03
    assert record["domain"]["error_category"] == "RuntimeError"


def test_hash_reference_none_returns_none() -> None:
    """hash_reference(None) must return None (line 55)."""
    assert hash_reference(None) is None


def test_hash_reference_empty_string_returns_none() -> None:
    """hash_reference('') must return None because text is falsy (line 61)."""
    assert hash_reference("") is None


def test_config_fingerprint_non_mapping_returns_none() -> None:
    """config_fingerprint returns None for non-Mapping arguments (line 67)."""
    assert config_fingerprint(None) is None
    assert config_fingerprint("not-a-mapping") is None
    assert config_fingerprint(42) is None
    assert config_fingerprint([1, 2, 3]) is None


def test_append_fleet_records_empty_list_is_noop(tmp_path) -> None:
    """append_fleet_records returns immediately on an empty sequence (line 130)."""
    path = tmp_path / "fleet.ndjson"
    append_fleet_records([], path=path)
    # File must not have been created at all.
    assert not path.exists()

    # Also works with an empty tuple.
    append_fleet_records((), path=path)
    assert not path.exists()


def test_json_safe_non_serialisable_falls_back_to_str(tmp_path) -> None:
    """_json_safe converts non-JSON-serialisable objects to their str() (line 163)."""
    from pa_core.llm.langsmith_fleet import _json_safe

    class CustomObj:
        def __repr__(self):
            return "CustomObj()"

        def __str__(self):
            return "custom-object-value"

    result = _json_safe(CustomObj())
    assert result == "custom-object-value"

    # Verify it round-trips cleanly through append_fleet_records.
    import json

    record = build_fleet_record(
        FleetContext(
            operation="test-op",
            extra={"my_obj": CustomObj()},
        )
    )
    path = tmp_path / "fleet.ndjson"
    append_fleet_records([record], path=path)
    stored = json.loads(path.read_text().splitlines()[-1])
    assert stored["domain"]["my_obj"] == "custom-object-value"


def test_is_current_fleet_record_line_empty_string_returns_false() -> None:
    """_is_current_fleet_record_line('') must return False (line 168)."""
    from pa_core.llm.langsmith_fleet import _is_current_fleet_record_line

    assert _is_current_fleet_record_line("") is False
    # Confirm non-empty but invalid JSON is also rejected.
    assert _is_current_fleet_record_line("{bad json") is False


_FLEET_PROVIDERS = ("openai", "anthropic", "azure_openai")
_PROVIDER_CREDENTIALS = {
    "openai": {"api_key": "fleet-test-key"},
    "anthropic": {"api_key": "fleet-test-key"},
    "azure_openai": {
        "api_key": "fleet-test-key",
        "azure_endpoint": "https://fleet.example.invalid",
        "api_version": "2024-10-21",
    },
}
_MODEL_MATRIX = (
    pytest.param("default", None, None, id="default"),
    pytest.param("explicit", "custom-model-2713", None, id="explicit"),
    pytest.param("env", None, "env-model-2713", id="env"),
)


def _provider_config_for_case(
    provider: str,
    model_case: str,
    explicit_model: str | None,
    env_model: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    from dashboard.components.llm_settings import resolve_llm_provider_config
    from pa_core.llm.provider import LLMProviderConfig, effective_model_name

    if model_case == "env":
        assert env_model is not None
        monkeypatch.setenv("PA_LLM_MODEL", env_model)
        resolve_kwargs: dict[str, object] = {
            "provider": provider,
            "api_key": "fleet-test-key",
        }
        if provider == "azure_openai":
            resolve_kwargs["base_url"] = "https://fleet.example.invalid"
            resolve_kwargs["api_version"] = "2024-10-21"
        config = resolve_llm_provider_config(**resolve_kwargs)
        return config, env_model

    if model_case == "explicit":
        assert explicit_model is not None
        monkeypatch.setenv("PA_LLM_MODEL", "conflicting-env-model-2713")
        resolve_kwargs: dict[str, object] = {
            "provider": provider,
            "api_key": "fleet-test-key",
            "model": explicit_model,
        }
        if provider == "azure_openai":
            resolve_kwargs["base_url"] = "https://fleet.example.invalid"
            resolve_kwargs["api_version"] = "2024-10-21"
        config = resolve_llm_provider_config(**resolve_kwargs)
        return config, explicit_model

    expected = effective_model_name(provider, None)
    config = LLMProviderConfig(
        provider_name=provider,
        credentials=dict(_PROVIDER_CREDENTIALS[provider]),
        model_name=None,
    )
    return config, expected


_CONFIG_PATCH_REPLY = (
    '{"patch":{"set":{"n_simulations":5000}},"summary":"Updated n_simulations.","risk_flags":[]}'
)


def _install_offline_provider_recorder(monkeypatch: pytest.MonkeyPatch, provider: str) -> dict:
    import sys
    import types
    from types import SimpleNamespace
    from unittest.mock import Mock

    captured: dict = {}

    if provider == "anthropic":

        class _RecordingAnthropic:
            def __init__(self, **kwargs):
                captured["constructor"] = kwargs

            def invoke(self, _prompt):
                return SimpleNamespace(content=_CONFIG_PATCH_REPLY)

        monkeypatch.setitem(
            sys.modules,
            "langchain_anthropic",
            types.SimpleNamespace(ChatAnthropic=_RecordingAnthropic),
        )
        captured["model_field"] = "model_name"
    else:
        sdk = Mock(
            return_value=SimpleNamespace(
                invoke=lambda _prompt: SimpleNamespace(content=_CONFIG_PATCH_REPLY)
            )
        )
        monkeypatch.setitem(
            sys.modules,
            "langchain_openai",
            types.SimpleNamespace(ChatOpenAI=sdk, AzureChatOpenAI=sdk),
        )
        captured["sdk"] = sdk
        captured["model_field"] = "model"

    class _FakePrompt:
        @staticmethod
        def from_messages(_messages):
            return _FakePrompt()

        def __or__(self, client):
            return client

    monkeypatch.setitem(
        sys.modules,
        "langchain_core.prompts",
        types.SimpleNamespace(ChatPromptTemplate=_FakePrompt),
    )
    return captured


def _constructor_model_name(captured: dict) -> str:
    if "constructor" in captured:
        return str(captured["constructor"][captured["model_field"]])
    return str(captured["sdk"].call_args.kwargs["model"])


def _compare_fixture_paths(tmp_path):
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.01], "monthly_CVaR": [-0.03]}).to_excel(
        prior_output, sheet_name="Summary", index=False
    )
    prior_manifest = tmp_path / "prior.json"
    prior_manifest.write_text(json.dumps({"seed": 1, "cli_args": {"output": str(prior_output)}}))
    return prior_manifest


@pytest.mark.parametrize("provider", _FLEET_PROVIDERS)
@pytest.mark.parametrize(("model_case", "explicit_model", "env_model"), _MODEL_MATRIX)
def test_explain_fleet_model_matches_constructor(
    monkeypatch, tmp_path, provider, model_case, explicit_model, env_model
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.result_explain as result_explain

    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    monkeypatch.setattr(
        result_explain, "langsmith_tracing_context", lambda **_kwargs: nullcontext()
    )

    config, expected_model = _provider_config_for_case(
        provider, model_case, explicit_model, env_model, monkeypatch
    )
    captured = _install_offline_provider_recorder(monkeypatch, provider)

    explain_results_details(
        pd.DataFrame(
            {
                "monthly_TE": [0.02, 0.03],
                "stress_delta": [0.01, -0.04],
                "Agent": ["A", "B"],
            }
        ),
        {"run_name": "fleet-explain", "seed": 5},
        llm_config=config,
        tracing_enabled=False,
    )

    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["model"] == expected_model
    assert _constructor_model_name(captured) == expected_model


@pytest.mark.parametrize("provider", _FLEET_PROVIDERS)
@pytest.mark.parametrize(("model_case", "explicit_model", "env_model"), _MODEL_MATRIX)
def test_compare_fleet_model_matches_constructor(
    monkeypatch, tmp_path, provider, model_case, explicit_model, env_model
) -> None:
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_module

    fleet_path = tmp_path / "fleet.ndjson"
    prior_manifest = _compare_fixture_paths(tmp_path)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    monkeypatch.setattr(
        compare_module, "langsmith_tracing_context", lambda **_kwargs: nullcontext()
    )

    config, expected_model = _provider_config_for_case(
        provider, model_case, explicit_model, env_model, monkeypatch
    )
    captured = _install_offline_provider_recorder(monkeypatch, provider)

    compare_runs(
        current_summary=pd.DataFrame(
            {"Agent": ["Total"], "monthly_TE": [0.04], "monthly_CVaR": [-0.02]}
        ),
        current_manifest={"previous_run": str(prior_manifest), "seed": 2},
        questions="What changed?",
        provider_config=config,
    )

    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["model"] == expected_model
    assert _constructor_model_name(captured) == expected_model


@pytest.mark.parametrize("provider", _FLEET_PROVIDERS)
@pytest.mark.parametrize(("model_case", "explicit_model", "env_model"), _MODEL_MATRIX)
def test_config_chat_fleet_model_matches_constructor(
    monkeypatch, tmp_path, provider, model_case, explicit_model, env_model
) -> None:
    from pa_core.llm.config_patch_chain import run_config_patch_provider_chain

    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_enabled", lambda: False)

    config, expected_model = _provider_config_for_case(
        provider, model_case, explicit_model, env_model, monkeypatch
    )
    captured = _install_offline_provider_recorder(monkeypatch, provider)

    result = run_config_patch_provider_chain(
        current_config={"n_simulations": 1000, "seed": 42},
        instruction="increase simulations",
        provider_config=config,
    )

    assert result.status == "accepted"
    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["model"] == expected_model
    assert _constructor_model_name(captured) == expected_model


def test_compare_legacy_openai_default_model_matches_constructor(monkeypatch, tmp_path) -> None:
    """Legacy compare path: env key only, no provider_config or provider_name."""
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_module
    from pa_core.llm.provider import effective_model_name

    fleet_path = tmp_path / "fleet.ndjson"
    prior_manifest = _compare_fixture_paths(tmp_path)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    monkeypatch.setenv("OPENAI_API_KEY", "fleet-test-key")
    monkeypatch.setattr(
        compare_module, "langsmith_tracing_context", lambda **_kwargs: nullcontext()
    )

    expected_model = effective_model_name("openai", None)
    captured = _install_offline_provider_recorder(monkeypatch, "openai")

    compare_runs(
        current_summary=pd.DataFrame(
            {"Agent": ["Total"], "monthly_TE": [0.04], "monthly_CVaR": [-0.02]}
        ),
        current_manifest={"previous_run": str(prior_manifest), "seed": 2},
        questions="What changed?",
    )

    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["provider"] == "openai"
    assert record["model"] == expected_model
    assert _constructor_model_name(captured) == expected_model


def test_compare_provider_free_no_secret_omits_model(monkeypatch, tmp_path) -> None:
    """Compare without credentials or provider wiring must not invent fleet model."""
    from contextlib import nullcontext

    import pa_core.llm.compare_runs as compare_module

    fleet_path = tmp_path / "fleet.ndjson"
    prior_manifest = _compare_fixture_paths(tmp_path)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_API_STRANSKE", raising=False)
    monkeypatch.delenv("PA_STREAMLIT_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))
    monkeypatch.setattr(
        compare_module, "langsmith_tracing_context", lambda **_kwargs: nullcontext()
    )
    captured = _install_offline_provider_recorder(monkeypatch, "openai")

    compare_runs(
        current_summary=pd.DataFrame(
            {"Agent": ["Total"], "monthly_TE": [0.04], "monthly_CVaR": [-0.02]}
        ),
        current_manifest={"previous_run": str(prior_manifest), "seed": 2},
        questions="What changed?",
    )

    if "sdk" in captured:
        captured["sdk"].assert_not_called()
    else:
        assert "constructor" not in captured

    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["status"] == "no_secret"
    assert "model" not in record


def test_no_secret_without_provider_omits_model(monkeypatch, tmp_path) -> None:
    fleet_path = tmp_path / "fleet.ndjson"
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setenv("PAEM_LANGSMITH_FLEET_PATH", str(fleet_path))

    explain_results_details(
        pd.DataFrame({"monthly_TE": [0.02], "stress_delta": [0.01], "Agent": ["A"]}),
        {"run_name": "fleet-no-provider", "seed": 1},
    )

    record = json.loads(fleet_path.read_text().splitlines()[-1])
    assert record["status"] == "no_secret"
    assert "model" not in record
