from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

if TYPE_CHECKING:
    from jsonschema import Draft202012Validator

EXPECTED_SCHEMA_VERSION = "fact-set/v1"
EXPECTED_FACT_SCHEMA_VERSION = "tracked-variable/v1"
EXPECTED_ONTOLOGY_KEY = "perf.period_return"
EXPECTED_UNIT = "ratio_per_period"
EXPECTED_FREQUENCY = "M"
EXPECTED_DICTIONARY_VERSION = "1"

ENTITY_REF_RE = re.compile(r"^[a-z0-9_]+:[a-z0-9][a-z0-9_.:-]*$")
DOCUMENT_ID_RE = re.compile(r"^document:([a-f0-9]{64})$")
PERIOD_END_RE = re.compile(
    r"^[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])$"
)
CURRENCY_RE = re.compile(r"^[A-Z]{3}$")
RETURN_BASIS_VALUES = frozenset({"net", "gross"})

_CHECKOUT_SCHEMA_DIR = (
    Path(__file__).resolve().parents[2] / "docs" / "contracts" / "schemas"
)


def _schema_bytes(name: str) -> bytes:
    checkout_path = _CHECKOUT_SCHEMA_DIR / name
    if checkout_path.is_file():
        return checkout_path.read_bytes()
    packaged = resources.files("pa_core.contract_schemas").joinpath(name)
    if packaged.is_file():
        return packaged.read_bytes()
    raise FileNotFoundError(
        f"contract schema {name!r} not found in checkout ({checkout_path}) "
        "or packaged wheel data (pa_core.contract_schemas)"
    )


def _load_schema(name: str) -> dict[str, Any]:
    loaded: Any = json.loads(_schema_bytes(name).decode("utf-8"))
    if not isinstance(loaded, dict):
        raise RuntimeError(f"schema {name} must be a JSON object")
    return loaded


@lru_cache(maxsize=1)
def _fact_set_validator() -> Draft202012Validator:
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    fact_set = _load_schema("fact-set-v1.schema.json")
    tracked_variable = _load_schema("tracked-variable-v1.schema.json")
    evidence = _load_schema("evidence-object-v1.schema.json")
    registry = Registry().with_resources(
        [
            (fact_set["$id"], Resource.from_contents(fact_set)),
            (tracked_variable["$id"], Resource.from_contents(tracked_variable)),
            (evidence["$id"], Resource.from_contents(evidence)),
        ]
    )
    return Draft202012Validator(fact_set, registry=registry)


@lru_cache(maxsize=1)
def _tracked_variable_validator() -> Draft202012Validator:
    from jsonschema import Draft202012Validator
    from referencing import Registry, Resource

    tracked_variable = _load_schema("tracked-variable-v1.schema.json")
    evidence = _load_schema("evidence-object-v1.schema.json")
    registry = Registry().with_resources(
        [
            (tracked_variable["$id"], Resource.from_contents(tracked_variable)),
            (evidence["$id"], Resource.from_contents(evidence)),
        ]
    )
    return Draft202012Validator(tracked_variable, registry=registry)


def _schema_errors(
    validator: Draft202012Validator,
    instance: Any,
    *,
    prefix: str,
) -> list[str]:
    messages: list[str] = []
    for err in sorted(validator.iter_errors(instance), key=lambda e: list(e.absolute_path)):
        pointer = "/".join(str(p) for p in err.absolute_path)
        messages.append(f"{prefix}: schema validation failed ({err.validator}) at /{pointer}")
    return messages


def _validate_envelope(payload: dict[str, Any], path: Path) -> None:
    p = str(path)
    envelope_stub: dict[str, Any] = {
        "schema_version": payload.get("schema_version"),
        "producer": payload.get("producer"),
        "dictionary_version": payload.get("dictionary_version"),
        "facts": [],
    }
    for message in _schema_errors(_fact_set_validator(), envelope_stub, prefix=p):
        raise ValueError(message)
    producer = payload.get("producer")
    if not isinstance(producer, str) or not producer.strip():
        raise ValueError(f"{p}: producer must be a non-empty string")
    dictionary_version = payload.get("dictionary_version")
    if dictionary_version != EXPECTED_DICTIONARY_VERSION:
        raise ValueError(
            f"{p}: dictionary_version {dictionary_version!r} does not match "
            f"expected {EXPECTED_DICTIONARY_VERSION!r}"
        )


def _superseded_variable_ids(facts: list[Any]) -> set[str]:
    superseded: set[str] = set()
    for item in facts:
        if not isinstance(item, dict):
            continue
        supersedes = item.get("supersedes_variable_id")
        if isinstance(supersedes, str) and supersedes.strip():
            superseded.add(supersedes)
    return superseded


def _parse_period_end(period_end_raw: str, *, path: Path, variable_id: str) -> pd.Timestamp:
    p = str(path)
    if "T" in period_end_raw or "+" in period_end_raw or period_end_raw.endswith("Z"):
        raise ValueError(
            f"{p}: fact {variable_id!r} has invalid period_end {period_end_raw!r}"
        )
    if not PERIOD_END_RE.fullmatch(period_end_raw):
        raise ValueError(
            f"{p}: fact {variable_id!r} has invalid period_end {period_end_raw!r}"
        )
    try:
        parsed = date.fromisoformat(period_end_raw)
    except ValueError as exc:
        raise ValueError(
            f"{p}: fact {variable_id!r} has invalid period_end {period_end_raw!r}"
        ) from exc
    if parsed.isoformat() != period_end_raw:
        raise ValueError(
            f"{p}: fact {variable_id!r} has invalid period_end {period_end_raw!r}"
        )
    return pd.Timestamp(parsed)


def _validate_return_fact(fact: dict[str, Any], *, path: Path) -> None:
    p = str(path)
    var_id = fact.get("variable_id")
    label = repr(var_id) if isinstance(var_id, str) else "fact"

    if fact.get("schema_version") != EXPECTED_FACT_SCHEMA_VERSION:
        raise ValueError(
            f"{p}: fact {label} has unsupported schema_version "
            f"{fact.get('schema_version')!r}; expected {EXPECTED_FACT_SCHEMA_VERSION!r}"
        )

    for message in _schema_errors(_tracked_variable_validator(), fact, prefix=p):
        raise ValueError(message)

    entity_ref = fact.get("entity_ref")
    if not isinstance(entity_ref, str) or not ENTITY_REF_RE.fullmatch(entity_ref):
        raise ValueError(f"{p}: fact {label} has invalid entity_ref {entity_ref!r}")

    document_id = fact.get("document_id")
    doc_match = (
        DOCUMENT_ID_RE.fullmatch(document_id) if isinstance(document_id, str) else None
    )
    if doc_match is None:
        raise ValueError(f"{p}: fact {label} has invalid document_id {document_id!r}")
    doc_hash = doc_match.group(1)

    return_basis = fact.get("return_basis")
    if not isinstance(return_basis, str) or return_basis not in RETURN_BASIS_VALUES:
        raise ValueError(
            f"{p}: fact {label} has invalid return_basis {return_basis!r}; "
            f"expected one of {sorted(RETURN_BASIS_VALUES)}"
        )

    currency = fact.get("currency")
    if not isinstance(currency, str) or not CURRENCY_RE.fullmatch(currency):
        raise ValueError(f"{p}: fact {label} has invalid currency {currency!r}")

    evidence = fact.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError(f"{p}: fact {label} is missing evidence")
    if evidence.get("fact_ref") != var_id:
        raise ValueError(
            f"{p}: fact {label} evidence.fact_ref {evidence.get('fact_ref')!r} "
            f"must equal variable_id"
        )
    if evidence.get("source_id") != doc_hash:
        raise ValueError(
            f"{p}: fact {label} evidence.source_id {evidence.get('source_id')!r} "
            f"must equal document hash {doc_hash!r}"
        )
    locator = evidence.get("locator")
    if not isinstance(locator, dict) or not isinstance(locator.get("page"), int):
        raise ValueError(f"{p}: fact {label} evidence requires locator.page")

    provenance = fact.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{p}: fact {label} is missing provenance")
    if not isinstance(provenance.get("document"), dict):
        raise ValueError(f"{p}: fact {label} provenance.document is required")
    if not isinstance(provenance.get("mirror"), dict):
        raise ValueError(f"{p}: fact {label} provenance.mirror is required")


def load_fact_set_index_returns(
    path: str | Path,
    *,
    entity_ref: str | None = None,
) -> pd.Series:
    """Load monthly index returns from a ``fact-set/v1`` JSON file.

    Parameters
    ----------
    path
        Path to a ``fact-set/v1`` JSON file.
    entity_ref
        Optional entity identifier to select when the file contains multiple
        entities with ``perf.period_return`` facts.

    Returns
    -------
    pd.Series
        Monthly return floats indexed by a :class:`pandas.DatetimeIndex` of
        ``period_end`` dates in ascending chronological order, named after the
        selected ``entity_ref``. The returned series carries ``attrs`` keys
        ``frequency`` (``"monthly"``), ``source_path``, ``source_sha256``
        (SHA-256 hex digest of the file bytes), and ``fact_refs`` (the
        ``variable_id`` values in date order).

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file is not valid ``fact-set/v1``, contains zero or ambiguous
        entities, violates the ``ratio_per_period`` / ``M`` contract, has a
        repeated ``period_end``, or contains invalid values/dates.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Fact-set file not found: {p}")

    raw_bytes = p.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{p}: failed to parse JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"{p}: expected a JSON object at top level")

    schema_version = payload.get("schema_version")
    if schema_version != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"{p}: unsupported schema_version {schema_version!r}; "
            f"expected {EXPECTED_SCHEMA_VERSION!r}"
        )

    facts = payload.get("facts")
    if not isinstance(facts, list):
        raise ValueError(f"{p}: expected 'facts' to be a list")

    _validate_envelope(payload, p)

    superseded = _superseded_variable_ids(facts)

    return_facts: list[dict[str, object]] = []
    for idx, item in enumerate(facts):
        if not isinstance(item, dict):
            raise ValueError(f"{p}: facts[{idx}] must be a JSON object")
        if item.get("ontology_key") != EXPECTED_ONTOLOGY_KEY:
            continue
        var_id = item.get("variable_id")
        if isinstance(var_id, str) and var_id in superseded:
            continue
        return_facts.append(item)

    if not return_facts:
        raise ValueError(f"{p}: no {EXPECTED_ONTOLOGY_KEY!r} facts found")

    for fact in return_facts:
        if isinstance(fact, dict):
            _validate_return_fact(fact, path=p)

    entities_set: set[str] = set()
    for idx, fact in enumerate(return_facts):
        ent = fact.get("entity_ref")
        if not isinstance(ent, str) or not ent.strip():
            raise ValueError(
                f"{p}: return fact {fact.get('variable_id', idx)!r} is missing a valid 'entity_ref'"
            )
        entities_set.add(ent)

    entities = sorted(entities_set)
    if entity_ref is None:
        if len(entities) != 1:
            entities_display = ", ".join(entities)
            raise ValueError(
                f"{p}: expected exactly one entity_ref, found {len(entities)}: {entities_display}"
            )
        selected_entity = entities[0]
        kept_facts = return_facts
    else:
        kept_facts = [fact for fact in return_facts if fact.get("entity_ref") == entity_ref]
        if not kept_facts:
            entities_display = ", ".join(entities)
            raise ValueError(
                f"{p}: entity_ref {entity_ref!r} not found; entities found: {entities_display}"
            )
        selected_entity = entity_ref

    records: list[tuple[pd.Timestamp, float, str]] = []
    seen_dates: set[pd.Timestamp] = set()

    for idx, fact in enumerate(kept_facts):
        var_id = fact.get("variable_id")
        if not isinstance(var_id, str) or not var_id.strip():
            raise ValueError(f"{p}: kept fact at index {idx} is missing a valid 'variable_id'")

        unit = fact.get("unit")
        if unit != EXPECTED_UNIT:
            raise ValueError(
                f"{p}: fact {var_id!r} has unsupported unit {unit!r}; expected {EXPECTED_UNIT!r}"
            )

        frequency = fact.get("frequency")
        if frequency != EXPECTED_FREQUENCY:
            raise ValueError(
                f"{p}: fact {var_id!r} has unsupported frequency {frequency!r}; "
                f"expected {EXPECTED_FREQUENCY!r}"
            )

        period_end_raw = fact.get("period_end")
        if not isinstance(period_end_raw, str) or not period_end_raw.strip():
            raise ValueError(f"{p}: fact {var_id!r} is missing a valid 'period_end'")
        period_end = _parse_period_end(period_end_raw, path=p, variable_id=var_id)

        if period_end in seen_dates:
            raise ValueError(
                f"{p}: repeated period_end {period_end_raw!r} for entity {selected_entity!r}"
            )
        seen_dates.add(period_end)

        raw_value = fact.get("value")
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
            raise ValueError(f"{p}: fact {var_id!r} has non-numeric value {raw_value!r}")
        value = float(raw_value)
        if not math.isfinite(value):
            raise ValueError(f"{p}: fact {var_id!r} has non-finite value {raw_value!r}")

        records.append((period_end, value, var_id))

    records.sort(key=lambda item: item[0])

    index = pd.DatetimeIndex([item[0] for item in records])
    values = [item[1] for item in records]
    fact_refs = [item[2] for item in records]

    series = pd.Series(values, index=index, dtype=float, name=selected_entity)
    series.attrs["frequency"] = "monthly"
    series.attrs["source_path"] = str(p)
    series.attrs["source_sha256"] = source_sha256
    series.attrs["fact_refs"] = fact_refs
    return series