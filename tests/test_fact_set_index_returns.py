from __future__ import annotations

import hashlib
import json

import pytest

from pa_core.cli import main
from pa_core.data import load_fact_set_index_returns
from pa_core.data.fact_set_returns import load_fact_set_index_returns as _loader_impl


def _period_return_fact(
    variable_id: str,
    period_end: str,
    value: float,
    *,
    entity_ref: str = "index:sp500",
    **overrides: object,
) -> dict[str, object]:
    fact: dict[str, object] = {
        "schema_version": "tracked-variable/v1",
        "variable_id": variable_id,
        "ontology_key": "perf.period_return",
        "entity_ref": entity_ref,
        "period_end": period_end,
        "frequency": "M",
        "value": value,
        "unit": "ratio_per_period",
    }
    fact.update(overrides)
    return fact


def _write_fact_set(tmp_path, facts: list[dict[str, object]]) -> tuple[object, str]:
    payload = {
        "schema_version": "fact-set/v1",
        "producer": "test/producer",
        "dictionary_version": "1",
        "facts": facts,
    }
    path = tmp_path / "index_facts.json"
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, digest


def test_load_fact_set_index_returns_exported_from_pa_core_data() -> None:
    assert load_fact_set_index_returns is _loader_impl


def test_reads_monthly_returns_in_date_order(tmp_path) -> None:
    facts = [
        _period_return_fact("var:2024-03", "2024-03-31", 0.03),
        _period_return_fact("var:2024-01", "2024-01-31", 0.01),
        _period_return_fact("var:2024-02", "2024-02-29", 0.02),
    ]
    path, expected_sha = _write_fact_set(tmp_path, facts)

    series = load_fact_set_index_returns(path)

    assert list(series.values) == [0.01, 0.02, 0.03]
    assert series.index.is_monotonic_increasing
    assert list(zip([str(d.date()) for d in series.index], series.attrs["fact_refs"])) == [
        ("2024-01-31", "var:2024-01"),
        ("2024-02-29", "var:2024-02"),
        ("2024-03-31", "var:2024-03"),
    ]
    assert [str(d.date()) for d in series.index] == [
        "2024-01-31",
        "2024-02-29",
        "2024-03-31",
    ]
    assert series.attrs["fact_refs"] == ["var:2024-01", "var:2024-02", "var:2024-03"]
    assert series.attrs["source_sha256"] == expected_sha
    assert series.attrs["source_path"] == str(path)
    assert series.attrs["frequency"] == "monthly"
    assert series.name == "index:sp500"


def test_percent_unit_is_refused(tmp_path) -> None:
    facts = [
        _period_return_fact("var:bad-unit", "2024-01-31", 0.01, unit="percent_per_period"),
    ]
    path, _ = _write_fact_set(tmp_path, facts)

    with pytest.raises(ValueError, match="ratio_per_period"):
        load_fact_set_index_returns(path)


def test_non_monthly_frequency_is_refused(tmp_path) -> None:
    facts = [
        _period_return_fact("var:bad-freq", "2024-01-31", 0.01, frequency="D"),
    ]
    path, _ = _write_fact_set(tmp_path, facts)

    with pytest.raises(ValueError, match="requires frequency 'M'"):
        load_fact_set_index_returns(path)


def test_two_entities_need_entity_ref(tmp_path) -> None:
    facts = [
        _period_return_fact("var:a", "2024-01-31", 0.01, entity_ref="index:one"),
        _period_return_fact("var:b", "2024-02-29", 0.02, entity_ref="index:two"),
    ]
    path, _ = _write_fact_set(tmp_path, facts)

    with pytest.raises(ValueError, match="index:one") as exc_info:
        load_fact_set_index_returns(path)
    assert "index:two" in str(exc_info.value)


def test_repeated_period_end_is_refused(tmp_path) -> None:
    facts = [
        _period_return_fact("var:dup-a", "2024-01-31", 0.01),
        _period_return_fact("var:dup-b", "2024-01-31", 0.02),
    ]
    path, _ = _write_fact_set(tmp_path, facts)

    with pytest.raises(ValueError, match="Duplicate period_end"):
        load_fact_set_index_returns(path)


def test_ignores_facts_without_period_return_ontology(tmp_path) -> None:
    facts = [
        _period_return_fact("var:2024-01", "2024-01-31", 0.01),
        {
            "schema_version": "tracked-variable/v1",
            "variable_id": "var:noise",
            "ontology_key": "meta.note",
            "entity_ref": "index:sp500",
            "value": "ignored",
        },
    ]
    path, _ = _write_fact_set(tmp_path, facts)

    series = load_fact_set_index_returns(path)

    assert list(series.values) == [0.01]
    assert series.attrs["fact_refs"] == ["var:2024-01"]


def test_entity_ref_disambiguates_two_entities(tmp_path) -> None:
    facts = [
        _period_return_fact("var:one", "2024-01-31", 0.01, entity_ref="index:one"),
        _period_return_fact("var:two", "2024-02-29", 0.02, entity_ref="index:two"),
    ]
    path, _ = _write_fact_set(tmp_path, facts)

    series = load_fact_set_index_returns(path, entity_ref="index:two")

    assert series.name == "index:two"
    assert list(series.values) == [0.02]
    assert series.attrs["fact_refs"] == ["var:two"]


def test_wrong_schema_version_is_refused(tmp_path) -> None:
    path = tmp_path / "bad_schema.json"
    path.write_text(
        json.dumps({"schema_version": "fact-set/v0", "facts": []}, indent=2) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="fact-set/v1"):
        load_fact_set_index_returns(path)


def test_cli_requires_index_or_index_facts_without_validate_only() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--config", "missing.yml"], emit_deprecation_warning=False)
    assert exc_info.value.code == 2


def test_cli_refuses_index_and_index_facts_together() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--config",
                "missing.yml",
                "--index",
                "index.csv",
                "--index-facts",
                "facts.json",
            ],
            emit_deprecation_warning=False,
        )
    assert exc_info.value.code == 2
