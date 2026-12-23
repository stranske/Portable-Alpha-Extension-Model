from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from pa_core.cli import main as cli_main
from pa_core.data import load_fact_set_index_returns

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DOCS_SCHEMA_DIR = _REPO_ROOT / "docs" / "contracts" / "schemas"

_TEST_DOC_HASH = "a" * 64


def _make_fact(
    *,
    variable_id: str,
    period_end: str,
    value: Any,
    entity_ref: str = "fund:tsp_c_fund",
    ontology_key: str = "perf.period_return",
    unit: str = "ratio_per_period",
    frequency: str = "M",
    return_basis: str = "net",
    currency: str = "USD",
    supersedes_variable_id: str | None = None,
    schema_version: str = "tracked-variable/v1",
) -> dict[str, Any]:
    document_id = f"document:{_TEST_DOC_HASH}"
    fact: dict[str, Any] = {
        "schema_version": schema_version,
        "variable_id": variable_id,
        "ontology_key": ontology_key,
        "entity_ref": entity_ref,
        "document_id": document_id,
        "period_end": period_end,
        "frequency": frequency,
        "value": value,
        "unit": unit,
        "return_basis": return_basis,
        "currency": currency,
        "evidence": {
            "schema_version": "evidence-object/v1",
            "evidence_id": f"ev:{variable_id}",
            "fact_ref": variable_id,
            "source_id": _TEST_DOC_HASH,
            "method": "table",
            "excerpt": "1.23%",
            "locator": {"page": 1},
        },
        "provenance": {
            "document": {"source_id": "frtib:monthly"},
            "mirror": {
                "mirror_root": "/mirror",
                "blob_path": "returns.pdf",
                "page_anchor": "p1",
            },
        },
    }
    if supersedes_variable_id is not None:
        fact["supersedes_variable_id"] = supersedes_variable_id
    return fact


def _write_fact_set(
    path: Path,
    facts: list[dict[str, Any]],
    *,
    schema_version: str = "fact-set/v1",
) -> Path:
    payload = {
        "schema_version": schema_version,
        "producer": "stranske/Portable-Alpha-Extension-Model-tests",
        "dictionary_version": "1",
        "facts": facts,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_reads_monthly_returns_in_date_order(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "facts.json",
        [
            _make_fact(variable_id="var_mar", period_end="2026-03-31", value=0.021),
            _make_fact(variable_id="var_jan", period_end="2026-01-31", value=0.015),
            _make_fact(variable_id="var_feb", period_end="2026-02-28", value=-0.004),
        ],
    )
    expected_sha256 = hashlib.sha256(facts_path.read_bytes()).hexdigest()

    series = load_fact_set_index_returns(facts_path)

    assert isinstance(series, pd.Series)
    assert series.dtype == float
    assert series.name == "fund:tsp_c_fund"
    assert isinstance(series.index, pd.DatetimeIndex)
    assert list(series.index) == list(pd.DatetimeIndex(["2026-01-31", "2026-02-28", "2026-03-31"]))
    assert series.tolist() == pytest.approx([0.015, -0.004, 0.021])
    assert series.attrs["frequency"] == "monthly"
    assert series.attrs["source_path"] == str(facts_path)
    assert series.attrs["source_sha256"] == expected_sha256
    assert series.attrs["fact_refs"] == ["var_jan", "var_feb", "var_mar"]


def test_percent_unit_is_refused(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "percent_facts.json",
        [
            _make_fact(
                variable_id="var_jan",
                period_end="2026-01-31",
                value=1.5,
                unit="percent",
            ),
        ],
    )

    with pytest.raises(ValueError, match="ratio_per_period"):
        load_fact_set_index_returns(facts_path)


def test_two_entities_need_entity_ref(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "two_entities.json",
        [
            _make_fact(
                variable_id="var_c_jan",
                period_end="2026-01-31",
                value=0.012,
                entity_ref="fund:tsp_c_fund",
            ),
            _make_fact(
                variable_id="var_s_jan",
                period_end="2026-01-31",
                value=0.018,
                entity_ref="fund:tsp_s_fund",
            ),
        ],
    )

    with pytest.raises(ValueError) as exc_info:
        load_fact_set_index_returns(facts_path)
    msg = str(exc_info.value)
    assert "fund:tsp_c_fund" in msg
    assert "fund:tsp_s_fund" in msg

    selected = load_fact_set_index_returns(facts_path, entity_ref="fund:tsp_s_fund")
    assert selected.name == "fund:tsp_s_fund"
    assert selected.tolist() == pytest.approx([0.018])
    assert selected.attrs["fact_refs"] == ["var_s_jan"]

    with pytest.raises(ValueError) as unknown_exc:
        load_fact_set_index_returns(facts_path, entity_ref="fund:missing")
    unknown_msg = str(unknown_exc.value)
    assert "fund:tsp_c_fund" in unknown_msg
    assert "fund:tsp_s_fund" in unknown_msg


def test_repeated_period_end_is_refused(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "duplicate_date.json",
        [
            _make_fact(variable_id="var_jan_1", period_end="2026-01-31", value=0.01),
            _make_fact(variable_id="var_jan_2", period_end="2026-01-31", value=0.02),
        ],
    )

    with pytest.raises(ValueError, match="repeated period_end"):
        load_fact_set_index_returns(facts_path)


def test_cli_refuses_index_and_index_facts_together(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(
            [
                "--config",
                "cfg.yml",
                "--index",
                "idx.csv",
                "--index-facts",
                "facts.json",
            ],
            emit_deprecation_warning=False,
        )

    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert "--index-facts" in captured.err
    assert "--index" in captured.err


def test_ignores_non_return_facts(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "mixed_facts.json",
        [
            {
                "schema_version": "tracked-variable/v1",
                "variable_id": "var_fee",
                "ontology_key": "fees.management_fee_rate",
                "entity_ref": "fund:other_fund",
                "document_id": f"document:{_TEST_DOC_HASH}",
                "as_of": "2026-01-31",
                "value": 0.0075,
                "unit": "ratio_per_year",
                "evidence": {
                    "schema_version": "evidence-object/v1",
                    "evidence_id": "ev:var_fee",
                    "fact_ref": "var_fee",
                    "source_id": _TEST_DOC_HASH,
                    "method": "table",
                    "excerpt": "0.75%",
                    "locator": {"page": 2},
                },
                "provenance": {
                    "document": {"source_id": "legal:fee_schedule"},
                    "mirror": {
                        "mirror_root": "/mirror",
                        "blob_path": "fees.pdf",
                        "page_anchor": "p2",
                    },
                },
            },
            _make_fact(variable_id="var_jan", period_end="2026-01-31", value=0.01),
            _make_fact(variable_id="var_feb", period_end="2026-02-28", value=0.02),
        ],
    )

    series = load_fact_set_index_returns(facts_path)

    assert series.name == "fund:tsp_c_fund"
    assert series.tolist() == pytest.approx([0.01, 0.02])
    assert series.attrs["fact_refs"] == ["var_jan", "var_feb"]


def test_unsupported_schema_version_and_frequency_refused(tmp_path: Path) -> None:
    bad_schema = _write_fact_set(
        tmp_path / "v2.json",
        [_make_fact(variable_id="var_jan", period_end="2026-01-31", value=0.01)],
        schema_version="fact-set/v2",
    )
    with pytest.raises(ValueError, match="fact-set/v1"):
        load_fact_set_index_returns(bad_schema)

    bad_freq = _write_fact_set(
        tmp_path / "quarterly.json",
        [
            _make_fact(
                variable_id="var_q1",
                period_end="2026-03-31",
                value=0.03,
                frequency="Q",
            )
        ],
    )
    with pytest.raises(ValueError, match="frequency"):
        load_fact_set_index_returns(bad_freq)


def test_missing_file_and_invalid_inputs_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_fact_set_index_returns(tmp_path / "does_not_exist.json")

    empty_facts = _write_fact_set(tmp_path / "empty.json", [])
    with pytest.raises(ValueError, match="perf.period_return"):
        load_fact_set_index_returns(empty_facts)

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON"):
        load_fact_set_index_returns(bad_json)

    bad_value = _write_fact_set(
        tmp_path / "bool_value.json",
        [_make_fact(variable_id="var_jan", period_end="2026-01-31", value=True)],
    )
    with pytest.raises(ValueError, match="non-numeric|schema validation"):
        load_fact_set_index_returns(bad_value)


@pytest.mark.parametrize(
    "bad_value",
    [
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_non_finite_values_refused(tmp_path: Path, bad_value: Any) -> None:
    facts_path = _write_fact_set(
        tmp_path / f"non_finite_{bad_value}.json",
        [_make_fact(variable_id="var_jan", period_end="2026-01-31", value=bad_value)],
    )
    with pytest.raises(ValueError, match="non-finite|non-numeric|schema validation"):
        load_fact_set_index_returns(facts_path)


def test_finite_zero_accepted(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "zero.json",
        [_make_fact(variable_id="var_jan", period_end="2026-01-31", value=0.0)],
    )
    series = load_fact_set_index_returns(facts_path)
    assert series.tolist() == pytest.approx([0.0])


@pytest.mark.parametrize(
    "period_end",
    [
        "2026-01-31T12",
        "2026-01-31T12:00:00Z",
        "2026-13-01",
        "2026-02-30",
        "not-a-date",
    ],
)
def test_period_end_must_be_date_only(tmp_path: Path, period_end: str) -> None:
    facts_path = _write_fact_set(
        tmp_path / "bad_period.json",
        [_make_fact(variable_id="var_jan", period_end=period_end, value=0.01)],
    )
    with pytest.raises(ValueError, match="period_end"):
        load_fact_set_index_returns(facts_path)


def test_superseded_fact_is_ignored(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "supersession.json",
        [
            _make_fact(variable_id="var_orig", period_end="2026-01-31", value=0.01),
            _make_fact(
                variable_id="var_amend",
                period_end="2026-01-31",
                value=0.02,
                supersedes_variable_id="var_orig",
            ),
        ],
    )
    series = load_fact_set_index_returns(facts_path)
    assert series.tolist() == pytest.approx([0.02])
    assert series.attrs["fact_refs"] == ["var_amend"]


@pytest.mark.parametrize(
    "mutate_fact,match",
    [
        (lambda fact: fact.update({"entity_ref": "missing-colon"}), "entity_ref"),
        (lambda fact: fact.update({"document_id": "document:not-a-sha256"}), "document_id"),
        (lambda fact: fact.update({"return_basis": "pre-tax"}), "return_basis"),
        (lambda fact: fact.update({"currency": "usd"}), "currency"),
        (
            lambda fact: fact.update(
                {"evidence": {**fact["evidence"], "fact_ref": "other_var"}}
            ),
            "fact_ref",
        ),
        (
            lambda fact: fact.update(
                {"evidence": {**fact["evidence"], "source_id": "b" * 64}}
            ),
            "source_id",
        ),
        (lambda fact: fact["evidence"].pop("locator", None), "locator"),
        (lambda fact: fact.pop("provenance", None), r"provenance|schema validation"),
    ],
)
def test_invalid_return_fact_fields_refused(
    tmp_path: Path,
    mutate_fact: Callable[[dict[str, Any]], None],
    match: str,
) -> None:
    fact = _make_fact(variable_id="var_jan", period_end="2026-01-31", value=0.01)
    mutate_fact(fact)
    facts_path = _write_fact_set(tmp_path / "bad_fact.json", [fact])
    with pytest.raises(ValueError, match=match):
        load_fact_set_index_returns(facts_path)


@pytest.mark.parametrize(
    "payload,match",
    [
        (
            {
                "schema_version": "fact-set/v1",
                "producer": "   ",
                "dictionary_version": "1",
                "facts": [],
            },
            "producer",
        ),
        (
            {
                "schema_version": "fact-set/v1",
                "producer": "tests/unsupported-dictionary",
                "dictionary_version": "2",
                "facts": [],
            },
            "dictionary_version",
        ),
    ],
)
def test_invalid_fact_set_envelope_refused(
    tmp_path: Path,
    payload: dict[str, Any],
    match: str,
) -> None:
    facts_path = tmp_path / "bad_envelope.json"
    facts_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_fact_set_index_returns(facts_path)


def test_gross_return_basis_accepted(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "gross.json",
        [
            _make_fact(
                variable_id="var_jan",
                period_end="2026-01-31",
                value=0.01,
                return_basis="gross",
            ),
        ],
    )
    series = load_fact_set_index_returns(facts_path)
    assert series.tolist() == pytest.approx([0.01])


def test_tracked_variable_v2_refused(tmp_path: Path) -> None:
    facts_path = _write_fact_set(
        tmp_path / "tv2.json",
        [
            _make_fact(
                variable_id="var_jan",
                period_end="2026-01-31",
                value=0.01,
                schema_version="tracked-variable/v2",
            ),
        ],
    )
    with pytest.raises(ValueError, match="tracked-variable/v1|schema_version"):
        load_fact_set_index_returns(facts_path)


def test_cli_loads_index_facts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    facts_path = _write_fact_set(
        tmp_path / "facts.json",
        [
            _make_fact(variable_id="var_mar", period_end="2026-03-31", value=0.021),
            _make_fact(variable_id="var_jan", period_end="2026-01-31", value=0.015),
            _make_fact(variable_id="var_feb", period_end="2026-02-28", value=-0.004),
        ],
    )
    cfg_path = tmp_path / "cfg.yml"
    cfg_path.write_text(
        "N_SIMULATIONS: 2\nN_MONTHS: 3\nfinancing_mode: broadcast\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "out.xlsx"

    def _fail_csv_loader(*_args: Any, **_kwargs: Any) -> pd.Series:
        raise AssertionError("load_index_returns should not be called with --index-facts")

    monkeypatch.setattr("pa_core.data.load_index_returns", _fail_csv_loader)

    cli_main(
        [
            "--config",
            str(cfg_path),
            "--index-facts",
            str(facts_path),
            "--output",
            str(out_path),
            "--seed",
            "42",
        ],
        emit_deprecation_warning=False,
    )

    assert out_path.exists()
    manifest_path = out_path.with_name("manifest.json")
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_sha256 = hashlib.sha256(facts_path.read_bytes()).hexdigest()
    assert manifest["data_files"][str(facts_path)] == expected_sha256


def test_packaged_contract_schemas_match_docs() -> None:
    packaged_root = resources.files("pa_core.contract_schemas")
    packaged_names = sorted(
        entry.name
        for entry in packaged_root.iterdir()
        if entry.is_file() and entry.name.endswith(".json")
    )
    assert packaged_names, "expected packaged contract schema JSON files"
    docs_by_name = {path.name: path.read_bytes() for path in _DOCS_SCHEMA_DIR.glob("*.json")}
    for name in packaged_names:
        assert name in docs_by_name, f"missing docs/contracts/schemas/{name}"
        packaged_bytes = (packaged_root / name).read_bytes()
        assert packaged_bytes, f"packaged schema {name} must be non-empty"
        assert packaged_bytes == docs_by_name[name]


def test_missing_producer_rejected(tmp_path: Path) -> None:
    facts_path = tmp_path / "no_producer.json"
    payload = {
        "schema_version": "fact-set/v1",
        "dictionary_version": "1",
        "facts": [
            _make_fact(variable_id="var_jan", period_end="2026-01-31", value=0.01),
        ],
    }
    facts_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="producer|schema validation"):
        load_fact_set_index_returns(facts_path)


def test_missing_dictionary_version_rejected(tmp_path: Path) -> None:
    facts_path = tmp_path / "no_dictionary.json"
    payload = {
        "schema_version": "fact-set/v1",
        "producer": "tests/missing-dictionary",
        "facts": [
            _make_fact(variable_id="var_jan", period_end="2026-01-31", value=0.01),
        ],
    }
    facts_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="dictionary_version|schema validation"):
        load_fact_set_index_returns(facts_path)
