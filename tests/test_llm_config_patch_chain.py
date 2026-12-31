"""Tests for pa_core.llm.config_patch_chain helpers."""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from pa_core.llm import config_patch_chain, provider
from pa_core.llm.config_patch import ConfigPatchValidationError, empty_patch, validate_patch_dict
from pa_core.llm.config_patch_chain import (
    CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
    CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET,
    CONFIG_CHAT_SMOKE_INSTRUCTION,
    CONFIG_PATCH_LLM_MESSAGE_SPEC,
    ConfigPatchChainResult,
    _build_validation_error,
    _extract_trace_candidate,
    _split_trace_metadata,
    assert_exact_provider_config_chat_patch,
    build_config_patch_invoke_llm,
    build_config_patch_prompt,
    extract_llm_answer_text,
    invoke_config_patch_llm,
    parse_chain_output,
    run_config_patch_chain,
    run_config_patch_provider_chain,
)


def test_build_config_patch_invoke_llm_uses_production_message_spec(monkeypatch) -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda

    specs_seen: list[tuple[tuple[str, str], ...]] = []
    original_from_messages = ChatPromptTemplate.from_messages

    def spy_from_messages(messages):
        specs_seen.append(tuple((str(role), str(template)) for role, template in messages))
        return original_from_messages(messages)

    monkeypatch.setattr(ChatPromptTemplate, "from_messages", spy_from_messages)
    monkeypatch.setattr(
        provider,
        "create_llm",
        lambda _config: RunnableLambda(lambda _: AIMessage(content='{"patch": {"set": {}}}')),
    )
    config = provider.LLMProviderConfig("openai", {"api_key": "sk-synthetic"})

    invoke = build_config_patch_invoke_llm(config)
    assert invoke("increase simulations to 5000") == '{"patch": {"set": {}}}'
    assert specs_seen == [CONFIG_PATCH_LLM_MESSAGE_SPEC]


def test_offline_controls_reject_empty_wrong_and_heuristic_provider_edits(
    monkeypatch, socket_connect_guard
) -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda
    from langsmith import tracing_context

    monkeypatch.setattr(config_patch_chain, "_langsmith_enabled", lambda: False)
    monkeypatch.setattr(config_patch_chain, "record_fleet_event", lambda _event: None)
    config = provider.LLMProviderConfig("anthropic", {"api_key": "sk-synthetic"})

    def run_with_reply(reply: AIMessage) -> config_patch_chain.ConfigPatchChainResult:
        monkeypatch.setattr(provider, "create_llm", lambda _config: RunnableLambda(lambda _: reply))
        with tracing_context(enabled=False):
            return run_config_patch_provider_chain(
                current_config=CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
                instruction=CONFIG_CHAT_SMOKE_INSTRUCTION,
                provider_config=config,
            )

    expected_patch = {"set": CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET}
    accepted = run_with_reply(
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "A scalar replacement is needed."},
                {"type": "text", "text": json.dumps({"patch": expected_patch})},
            ]
        )
    )
    assert_exact_provider_config_chat_patch(accepted)

    for reply in (
        AIMessage(content=""),
        AIMessage(content=[{"type": "thinking", "thinking": "No reply."}]),
    ):
        with pytest.raises(ValueError, match="non-empty mapping"):
            run_with_reply(reply)

    for patch in ({}, {"set": {"n_simulations": 4000}}):
        result = run_with_reply(AIMessage(content=json.dumps({"patch": patch})))
        with pytest.raises(AssertionError, match="expected normalized patch set"):
            assert_exact_provider_config_chat_patch(result)

    extra_edit = {**expected_patch, "remove": ["sleeve_max_te"]}
    result = run_with_reply(AIMessage(content=json.dumps({"patch": extra_edit})))
    with pytest.raises(AssertionError, match="expected only patch.set"):
        assert_exact_provider_config_chat_patch(result)

    for fallback in (
        {"summary": "Applied heuristic instruction parsing."},
        {"risk_flags": ["llm_fallback_heuristic"]},
    ):
        result = run_with_reply(
            AIMessage(content=json.dumps({"patch": expected_patch, **fallback}))
        )
        with pytest.raises(AssertionError, match="heuristic"):
            assert_exact_provider_config_chat_patch(result)

    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    ("result", "match"),
    [
        (
            ConfigPatchChainResult(
                patch=empty_patch(),
                summary="",
                risk_flags=[],
                unknown_output_keys=[],
                status="rejected",
                error={"kind": "validation_error", "message": "bad patch"},
            ),
            "expected accepted provider patch",
        ),
        (
            ConfigPatchChainResult(
                patch=validate_patch_dict({"set": CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET}),
                summary="Applied heuristic instruction parsing.",
                risk_flags=[],
                unknown_output_keys=[],
                status="accepted",
            ),
            "heuristic summary",
        ),
        (
            ConfigPatchChainResult(
                patch=validate_patch_dict({"set": CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET}),
                summary="Increase simulations.",
                risk_flags=["llm_fallback_heuristic"],
                unknown_output_keys=[],
                status="accepted",
            ),
            "heuristic",
        ),
        (
            ConfigPatchChainResult(
                patch=validate_patch_dict({"set": {"n_simulations": 2500}}),
                summary="Wrong count.",
                risk_flags=[],
                unknown_output_keys=[],
                status="accepted",
            ),
            "expected normalized patch set",
        ),
        (
            ConfigPatchChainResult(
                patch=validate_patch_dict(
                    {
                        "set": CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET,
                        "remove": ["sleeve_max_te"],
                    }
                ),
                summary="Extra remove op.",
                risk_flags=[],
                unknown_output_keys=[],
                status="accepted",
            ),
            "expected only patch.set",
        ),
    ],
)
def test_assert_exact_provider_config_chat_patch_rejects_non_provider_edits(
    result: ConfigPatchChainResult,
    match: str,
) -> None:
    with pytest.raises(AssertionError, match=match):
        assert_exact_provider_config_chat_patch(result)


def test_build_prompt_validates_inputs_and_includes_custom_rules() -> None:
    with pytest.raises(TypeError, match="current_config"):
        build_config_patch_prompt(current_config=[], instruction="adjust")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="instruction"):
        build_config_patch_prompt(current_config={}, instruction="  ")

    prompt = build_config_patch_prompt(
        current_config={"n_simulations": 100}, instruction="  adjust  ", safety_rules=["No writes"]
    )

    assert '"n_simulations": 100' in prompt
    assert '[\n  "No writes"\n]' in prompt
    assert prompt.endswith("Instruction:\nadjust")


@pytest.mark.parametrize(
    ("raw_output", "expected_flags"),
    [
        ('{"patch": {"set": {"n_simulations": 5}}}', []),
        ("patch:\n  set:\n    n_simulations: 5", []),
        ({"patch": {}, "risk_flags": None}, []),
        ({"patch": {}, "risk_flags": "review"}, ["review"]),
        ({"patch": {}, "risk_flags": [" review ", "", "review", 3]}, ["review", "3"]),
    ],
)
def test_parse_chain_output_accepts_json_yaml_and_normalizes_risk_flags(
    raw_output, expected_flags
) -> None:
    assert parse_chain_output(raw_output).risk_flags == expected_flags


@pytest.mark.parametrize("language", ["yaml", "yml"])
def test_parse_chain_output_accepts_fenced_yaml(language: str) -> None:
    result = parse_chain_output(f"```{language}\npatch:\n  set:\n    n_simulations: 5000\n```")
    assert_exact_provider_config_chat_patch(result)


@pytest.mark.parametrize("raw_output", ["", "[]", 3, ("not", "a supported tuple")])
def test_parse_chain_output_rejects_non_mapping_payloads(raw_output) -> None:
    with pytest.raises(ValueError, match="mapping"):
        parse_chain_output(raw_output)  # type: ignore[arg-type]


def test_validation_error_includes_optional_type_metadata() -> None:
    error = ConfigPatchValidationError(
        "bad type", field_name="n_simulations", expected_type="integer", actual_type="string"
    )

    assert _build_validation_error(error) == {
        "kind": "validation_error",
        "message": "bad type",
        "unknown_keys": [],
        "unknown_paths": [],
        "field_name": "n_simulations",
        "expected_type": "integer",
        "actual_type": "string",
    }


def test_split_trace_metadata_handles_tuple_and_nested_candidates(monkeypatch) -> None:
    monkeypatch.setattr(
        "pa_core.llm.config_patch_chain._resolve_trace_url",
        lambda candidate: f"resolved:{candidate}" if candidate == "run-object" else None,
    )

    payload, trace_url = _split_trace_metadata(
        ({"patch": {}, "trace": {"nested": [None, "run-object"]}}, "fallback")
    )

    assert payload == {"patch": {}}
    assert trace_url == "resolved:run-object"
    assert _extract_trace_candidate(None) is None
    assert _extract_trace_candidate([{}, ["run-object"]]) == "resolved:run-object"


def test_split_trace_metadata_handles_string_tuple_alternate_url_and_missing_resolver(
    monkeypatch,
) -> None:
    # `_resolve_trace_url` honours LANGSMITH_TRACE_BASE_URL: pin it so a shell that sets it
    # cannot change the default URL asserted below.
    monkeypatch.delenv("LANGSMITH_TRACE_BASE_URL", raising=False)
    payload, trace_url = _split_trace_metadata(("payload", "trace-url"))
    assert payload == "payload"
    assert trace_url == "https://smith.langchain.com/r/trace-url"

    payload, trace_url = _split_trace_metadata(
        {"patch": {}, "langsmith_trace_url": " https://trace "}
    )
    assert payload == {"patch": {}}
    assert trace_url == "https://trace"

    assert _split_trace_metadata(3) == (3, None)
    monkeypatch.setattr("pa_core.llm.config_patch_chain._resolve_trace_url", None)
    assert _extract_trace_candidate({"first": "unresolved", "second": ["also-unresolved"]}) is None


def test_trace_candidate_skips_unresolved_metadata_before_using_next_match(monkeypatch) -> None:
    monkeypatch.setattr(
        "pa_core.llm.config_patch_chain._resolve_trace_url",
        lambda candidate: "resolved" if candidate == "good" else None,
    )

    assert _extract_trace_candidate({"trace_id": None, "run_id": "good"}) == "resolved"


def test_run_chain_records_rejections_errors_and_recording_failures(monkeypatch, caplog) -> None:
    recorded = []
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setattr(
        "pa_core.llm.config_patch_chain._langsmith_tracing_context", lambda **_: nullcontext()
    )
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", recorded.append)

    rejected = run_config_patch_chain(
        current_config={"n_simulations": 5},
        instruction="adjust",
        provider_name="provider",
        model_name="model",
        invoke_llm=lambda _: {"patch": {"set": {"unknown": 1}}},
    )
    assert rejected.status == "rejected"
    assert recorded[-1].status == "validation_failed"
    assert recorded[-1].error_category == "validation_error"

    def fail_record(_event) -> None:
        raise RuntimeError("telemetry unavailable")

    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", fail_record)
    with pytest.raises(RuntimeError, match="provider failed"):
        run_config_patch_chain(
            current_config={},
            instruction="adjust",
            invoke_llm=lambda _: (_ for _ in ()).throw(RuntimeError("provider failed")),
        )
    assert "Failed to record config-patch-chain fleet event" in caplog.text


@pytest.mark.parametrize(
    "raw_output",
    [
        "",
        "[]",
        "not-valid-json",
        3,
    ],
)
def test_run_chain_records_parse_failures(
    monkeypatch, fake_langsmith_run, raw_output
) -> None:
    recorded = []
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", recorded.append)
    instruction = "increase simulations to 5000"
    sensitive = "sensitive-provider-payload-marker"

    def invoke_llm(_prompt: str):
        if raw_output == "not-valid-json":
            return f"{raw_output}{sensitive}"
        return raw_output

    with pytest.raises(ValueError):
        run_config_patch_chain(
            current_config={"n_simulations": 1000},
            instruction=instruction,
            provider_name="openai",
            model_name="gpt-4o-mini",
            invoke_llm=invoke_llm,
        )

    assert len(recorded) == 1
    event = recorded[0]
    assert event.validation_status == "failed"
    assert event.error_category == "ValueError"
    assert event.status == "error"
    assert event.trace_id == fake_langsmith_run.run.id
    assert event.trace_url == fake_langsmith_run.run.url
    assert event.output_hash is None
    dumped = json.dumps(event.__dict__, default=str, sort_keys=True)
    assert instruction not in dumped
    assert sensitive not in dumped
    assert "chain output must be" not in dumped


def test_run_chain_parse_failure_still_raises_when_fleet_write_fails(
    monkeypatch, caplog
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setattr(
        "pa_core.llm.config_patch_chain._langsmith_tracing_context", lambda **_: nullcontext()
    )

    def fail_record(_event) -> None:
        raise RuntimeError("telemetry unavailable")

    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", fail_record)

    with pytest.raises(ValueError, match="mapping"):
        run_config_patch_chain(
            current_config={"n_simulations": 1000},
            instruction="adjust",
            provider_name="openai",
            model_name="gpt-4o-mini",
            invoke_llm=lambda _: "",
        )
    assert "Failed to record config-patch-chain fleet event" in caplog.text


def test_run_chain_rejects_non_callable_provider() -> None:
    with pytest.raises(TypeError, match="invoke_llm"):
        run_config_patch_chain(current_config={}, instruction="adjust", invoke_llm=None)  # type: ignore[arg-type]


def test_parse_chain_output_strips_unknown_keys_and_flags_risk() -> None:
    result = parse_chain_output(
        {
            "patch": {"set": {"n_simulations": 5000}},
            "summary": "Increase simulation count.",
            "risk_flags": ["low_risk"],
            "hallucinated": {"ignored": True},
        }
    )

    assert result.patch.set == {"n_simulations": 5000}
    assert result.summary == "Increase simulation count."
    assert result.unknown_output_keys == ["hallucinated"]
    assert "low_risk" in result.risk_flags
    assert "stripped_unknown_output_keys" in result.risk_flags
    assert result.risk_flags_detail["unknown_keys"] == ["hallucinated"]


def test_parse_chain_output_does_not_duplicate_unknown_output_risk_flag() -> None:
    result = parse_chain_output(
        {
            "patch": {"set": {"n_simulations": 5000}},
            "summary": "Increase simulation count.",
            "risk_flags": ["stripped_unknown_output_keys"],
            "hallucinated": {"ignored": True},
        }
    )

    assert result.unknown_output_keys == ["hallucinated"]
    assert result.risk_flags == ["stripped_unknown_output_keys"]


def test_parse_chain_output_rejects_invalid_patch_and_returns_structured_error() -> None:
    result = parse_chain_output(
        {
            "patch": {"set": {"fake_field": 123}},
            "summary": "Try to set unknown field.",
            "risk_flags": [],
        }
    )

    assert result.status == "rejected"
    assert result.error is not None
    assert result.error["unknown_keys"] == ["fake_field"]
    assert result.error["unknown_paths"] == ["patch.set.fake_field"]
    assert result.rejected_patch_keys == ["fake_field"]
    assert result.rejected_patch_paths == ["patch.set.fake_field"]
    assert "rejected_unknown_patch_fields" in result.risk_flags
    assert result.risk_flags_detail["rejected_patch_keys"] == ["fake_field"]


def test_parse_chain_output_rejects_out_of_float_range_numbers_without_crashing() -> None:
    """Untrusted JSON integers must enter the rejected state, not escape as OverflowError."""

    result = parse_chain_output(
        {
            "patch": {"set": {"total_fund_capital": 10**10000}},
            "summary": "Set capital.",
            "risk_flags": [],
        }
    )

    assert result.status == "rejected"
    assert result.patch.set == {}
    assert result.error == {
        "kind": "validation_error",
        "message": "field 'total_fund_capital' must be a finite float",
        "unknown_keys": [],
        "unknown_paths": [],
    }


def test_run_config_patch_chain_includes_trace_url_when_langsmith_enabled(
    monkeypatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setattr(
        "pa_core.llm.config_patch_chain._langsmith_tracing_context", lambda **_: nullcontext()
    )
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", lambda _event: None)

    class _CallbackRun:
        def get_run_url(self) -> str:
            return "https://smith.langchain.com/r/real-run-123"

    result = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        invoke_llm=lambda _prompt: {
            "patch": {"set": {"n_simulations": 5000}},
            "summary": "Updated n_simulations.",
            "risk_flags": [],
            "callback": _CallbackRun(),
        },
    )

    assert result.trace_url == "https://smith.langchain.com/r/real-run-123"
    assert result.patch.set["n_simulations"] == 5000


def test_run_config_patch_chain_has_no_trace_url_when_langsmith_disabled(monkeypatch) -> None:
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", lambda _event: None)

    result = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        invoke_llm=lambda _prompt: {
            "patch": {"set": {"n_simulations": 5000}},
            "summary": "Updated n_simulations.",
            "risk_flags": [],
        },
    )

    assert result.trace_url is None


def test_run_config_patch_chain_has_no_trace_url_when_callback_metadata_missing(
    monkeypatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setattr(
        "pa_core.llm.config_patch_chain._langsmith_tracing_context", lambda **_: nullcontext()
    )
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", lambda _event: None)

    result = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        invoke_llm=lambda _prompt: {
            "patch": {"set": {"n_simulations": 5000}},
            "summary": "Updated n_simulations.",
            "risk_flags": [],
        },
    )

    assert result.trace_url is None


def test_run_config_patch_chain_skips_tracing_when_helpers_unavailable(
    monkeypatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.setattr("pa_core.llm.config_patch_chain._langsmith_tracing_context", None)
    monkeypatch.setattr("pa_core.llm.config_patch_chain._resolve_trace_url", None)
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", lambda _event: None)

    result = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        invoke_llm=lambda _prompt: {
            "patch": {"set": {"n_simulations": 5000}},
            "summary": "Updated n_simulations.",
            "risk_flags": [],
            "trace_url": "https://smith.langchain.com/r/real-run-123",
        },
    )

    assert result.trace_url is None


def test_config_chat_string_output_carries_created_run_identity(
    monkeypatch, fake_langsmith_run, socket_connect_guard
) -> None:
    recorded = []
    active_during_invoke = []
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", recorded.append)

    def invoke_llm(_prompt: str) -> str:
        active_during_invoke.append(fake_langsmith_run.active)
        return json.dumps(
            {
                "patch": {"set": {"n_simulations": 5000}},
                "summary": "Updated n_simulations.",
                "risk_flags": [],
            }
        )

    result = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        provider_name="openai",
        model_name="gpt-4o-mini",
        invoke_llm=invoke_llm,
    )

    assert result.status == "accepted"
    assert result.patch.set["n_simulations"] == 5000
    assert result.trace_url == fake_langsmith_run.run.url
    assert fake_langsmith_run.run.id in result.trace_url
    assert len(recorded) == 1
    assert recorded[0].trace_url == fake_langsmith_run.run.url
    assert recorded[0].trace_id == fake_langsmith_run.run.id
    assert fake_langsmith_run.run.id in recorded[0].trace_url
    assert active_during_invoke == [fake_langsmith_run.run]
    assert fake_langsmith_run.active is None
    assert fake_langsmith_run.calls[0]["name"] == "config-patch"
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize("mode", ["missing-sdk", "no-key", "enter-failure"])
def test_config_chat_string_output_trace_controls_preserve_patch(
    monkeypatch, fake_langsmith_run, socket_connect_guard, mode: str
) -> None:
    recorded = []
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", recorded.append)

    if mode == "missing-sdk":
        monkeypatch.setitem(sys.modules, "langsmith", None)
    elif mode == "no-key":
        monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    else:
        fake_langsmith_run.fail_on = "enter"

    result = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        provider_name="openai",
        model_name="gpt-4o-mini",
        invoke_llm=lambda _prompt: json.dumps(
            {
                "patch": {"set": {"n_simulations": 5000}},
                "summary": "Updated n_simulations.",
                "risk_flags": [],
            }
        ),
    )

    assert result.status == "accepted"
    assert result.patch.set["n_simulations"] == 5000
    assert result.trace_url is None
    assert len(recorded) == 1
    assert recorded[0].trace_url is None
    assert recorded[0].trace_id is None
    if mode == "no-key":
        assert recorded[0].status == "no_secret"
    assert socket_connect_guard[0] == []


def test_config_chat_trace_exit_failure_preserves_patch_and_error_fleet_record(
    monkeypatch, fake_langsmith_run, socket_connect_guard
) -> None:
    recorded = []
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", recorded.append)
    fake_langsmith_run.fail_on = "exit"

    result = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        provider_name="openai",
        model_name="gpt-4o-mini",
        invoke_llm=lambda _prompt: json.dumps(
            {
                "patch": {"set": {"n_simulations": 5000}},
                "summary": "Updated n_simulations.",
                "risk_flags": [],
            }
        ),
    )

    assert result.status == "accepted"
    assert result.patch.set["n_simulations"] == 5000
    assert result.trace_url == fake_langsmith_run.run.url
    assert len(recorded) == 1
    assert recorded[0].status == "success"
    assert recorded[0].trace_id == fake_langsmith_run.run.id
    assert recorded[0].trace_url == fake_langsmith_run.run.url

    with pytest.raises(RuntimeError, match="model error"):
        run_config_patch_chain(
            current_config={"n_simulations": 1000},
            instruction="increase simulations to 5000",
            provider_name="openai",
            model_name="gpt-4o-mini",
            invoke_llm=lambda _prompt: (_ for _ in ()).throw(RuntimeError("model error")),
        )

    assert len(recorded) == 2
    assert recorded[1].status == "error"
    assert recorded[1].error_category == "RuntimeError"
    assert recorded[1].validation_status == "failed"
    assert recorded[1].trace_id == fake_langsmith_run.run.id
    assert recorded[1].trace_url == fake_langsmith_run.run.url
    assert fake_langsmith_run.active is None
    assert socket_connect_guard[0] == []


def test_config_chat_run_url_takes_precedence_and_falls_back_to_output_url(
    monkeypatch, fake_langsmith_run, socket_connect_guard
) -> None:
    recorded = []
    monkeypatch.setattr("pa_core.llm.config_patch_chain.record_fleet_event", recorded.append)

    output_url = "https://smith.langchain.com/r/output-fallback-url"
    payload = {
        "patch": {"set": {"n_simulations": 5000}},
        "summary": "Updated n_simulations.",
        "risk_flags": [],
        "trace_url": output_url,
    }

    result_with_run_url = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        provider_name="openai",
        model_name="gpt-4o-mini",
        invoke_llm=lambda _prompt: dict(payload),
    )

    assert result_with_run_url.status == "accepted"
    assert result_with_run_url.trace_url == fake_langsmith_run.run.url
    assert len(recorded) == 1
    assert recorded[0].trace_id == fake_langsmith_run.run.id
    assert recorded[0].trace_url == fake_langsmith_run.run.url

    monkeypatch.setattr(fake_langsmith_run.run, "url", None)

    result_with_fallback = run_config_patch_chain(
        current_config={"n_simulations": 1000},
        instruction="increase simulations to 5000",
        provider_name="openai",
        model_name="gpt-4o-mini",
        invoke_llm=lambda _prompt: dict(payload),
    )

    assert result_with_fallback.status == "accepted"
    assert result_with_fallback.trace_url == output_url
    assert len(recorded) == 2
    assert recorded[1].trace_id == fake_langsmith_run.run.id
    assert recorded[1].trace_url == output_url
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("  plain string  ", "plain string"),
        (None, ""),
        (SimpleNamespace(content="  plain content  "), "plain content"),
        (SimpleNamespace(content=""), ""),
        (SimpleNamespace(content="   \n  "), ""),
        (SimpleNamespace(content=None), ""),
        (
            SimpleNamespace(
                content=[
                    {"type": "thinking", "thinking": "Internal reasoning."},
                    {"type": "text", "text": ' {"patch": {"set": {"n_simulations": 5000}}} '},
                ]
            ),
            '{"patch": {"set": {"n_simulations": 5000}}}',
        ),
        (
            SimpleNamespace(
                content=[
                    {
                        "type": "thinking",
                        "thinking": '{"patch": {"set": {"n_simulations": 5000}}}',
                    }
                ]
            ),
            "",
        ),
        (
            SimpleNamespace(
                content=[
                    {"type": "thinking", "thinking": "Reasoning only."},
                    {"type": "text", "text": "   "},
                ]
            ),
            "",
        ),
        (
            SimpleNamespace(
                content=[
                    {"type": "tool_use", "text": "ignored"},
                    {"type": "text", "text": "kept"},
                ]
            ),
            "kept",
        ),
        (
            SimpleNamespace(
                content=[
                    "head ",
                    {"type": "thinking", "thinking": "skip"},
                    {"type": "text", "text": "tail"},
                ]
            ),
            "head tail",
        ),
        (
            SimpleNamespace(
                content=[
                    SimpleNamespace(type="thinking", thinking="Object-style reasoning."),
                    SimpleNamespace(type="tool_use", text="ignored"),
                    SimpleNamespace(type="text", text=" object answer "),
                ]
            ),
            "object answer",
        ),
        (
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="thinking",
                        thinking='{"patch": {"set": {"n_simulations": 5000}}}',
                    )
                ]
            ),
            "",
        ),
        (SimpleNamespace(content=42), "42"),
        (SimpleNamespace(text=None), "namespace(text=None)"),
        (
            SimpleNamespace(
                text="",
                content=[{"type": "thinking", "thinking": "must not fall back to content"}],
            ),
            "",
        ),
        (SimpleNamespace(text=lambda: "  callable text  "), "callable text"),
    ],
)
def test_extract_llm_answer_text_extracts_answer_and_excludes_thinking(
    response, expected: str
) -> None:
    assert extract_llm_answer_text(response) == expected


def test_mixed_thinking_and_plain_text_replies_produce_identical_provider_patch(
    monkeypatch, socket_connect_guard
) -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    monkeypatch.setattr(config_patch_chain, "_langsmith_enabled", lambda: False)
    monkeypatch.setattr(config_patch_chain, "record_fleet_event", lambda _event: None)
    config = provider.LLMProviderConfig("anthropic", {"api_key": "sk-synthetic"})
    payload_json = json.dumps(
        {
            "patch": {"set": dict(CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET)},
            "summary": "Increase simulations to 5000.",
            "risk_flags": [],
        }
    )

    def _run_reply(reply: AIMessage) -> ConfigPatchChainResult:
        monkeypatch.setattr(provider, "create_llm", lambda _cfg: RunnableLambda(lambda _: reply))
        return run_config_patch_provider_chain(
            current_config=CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
            instruction="Set the trial count to five thousand",
            provider_config=config,
        )

    mixed = _run_reply(
        AIMessage(
            content=[
                {"type": "thinking", "thinking": "Translate five thousand to 5000."},
                {"type": "text", "text": payload_json},
            ]
        )
    )
    plain = _run_reply(AIMessage(content=payload_json))

    assert mixed == plain
    assert_exact_provider_config_chat_patch(mixed)
    assert mixed.summary == "Increase simulations to 5000."
    assert mixed.risk_flags == []
    assert socket_connect_guard[0] == []


@pytest.mark.parametrize(
    "reply_factory",
    [
        lambda AIMessage: AIMessage(
            content=[
                {
                    "type": "thinking",
                    "thinking": json.dumps(
                        {"patch": {"set": CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET}}
                    ),
                }
            ]
        ),
        lambda _AIMessage: SimpleNamespace(
            content=[
                {
                    "type": "thinking",
                    "thinking": json.dumps(
                        {"patch": {"set": CONFIG_CHAT_SMOKE_EXPECTED_PATCH_SET}}
                    ),
                }
            ]
        ),
        lambda AIMessage: AIMessage(content=""),
        lambda AIMessage: AIMessage(content="   \n  "),
        lambda AIMessage: AIMessage(content=[{"type": "text", "text": ""}]),
        lambda AIMessage: AIMessage(
            content=[
                {"type": "thinking", "thinking": "Checking the simulation count."},
                {"type": "text", "text": "   "},
            ]
        ),
    ],
    ids=[
        "thinking-only-aimessage",
        "thinking-only-content-stub",
        "empty-string",
        "whitespace-string",
        "empty-text-block",
        "thinking-plus-whitespace-text",
    ],
)
def test_thinking_only_and_empty_text_replies_do_not_count_as_provider_edits(
    monkeypatch, socket_connect_guard, reply_factory
) -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    monkeypatch.setattr(config_patch_chain, "_langsmith_enabled", lambda: False)
    monkeypatch.setattr(config_patch_chain, "record_fleet_event", lambda _event: None)
    reply = reply_factory(AIMessage)
    monkeypatch.setattr(provider, "create_llm", lambda _config: RunnableLambda(lambda _: reply))
    config = provider.LLMProviderConfig("anthropic", {"api_key": "sk-synthetic"})

    assert invoke_config_patch_llm(CONFIG_CHAT_SMOKE_INSTRUCTION, provider_config=config) == ""
    with pytest.raises(ValueError, match="non-empty mapping"):
        run_config_patch_provider_chain(
            current_config=CONFIG_CHAT_SMOKE_CURRENT_CONFIG,
            instruction=CONFIG_CHAT_SMOKE_INSTRUCTION,
            provider_config=config,
        )
    assert socket_connect_guard[0] == []
