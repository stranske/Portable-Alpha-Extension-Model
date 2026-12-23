from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pandas as pd

EXPECTED_SCHEMA_VERSION = "fact-set/v1"
EXPECTED_ONTOLOGY_KEY = "perf.period_return"
EXPECTED_UNIT = "ratio_per_period"
EXPECTED_FREQUENCY = "M"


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

    return_facts: list[dict[str, object]] = []
    for idx, item in enumerate(facts):
        if not isinstance(item, dict):
            raise ValueError(f"{p}: facts[{idx}] must be a JSON object")
        if item.get("ontology_key") == EXPECTED_ONTOLOGY_KEY:
            return_facts.append(item)

    if not return_facts:
        raise ValueError(f"{p}: no {EXPECTED_ONTOLOGY_KEY!r} facts found")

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
        try:
            period_end = pd.Timestamp(period_end_raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(
                f"{p}: fact {var_id!r} has invalid period_end {period_end_raw!r}"
            ) from exc
        if pd.isna(period_end):
            raise ValueError(f"{p}: fact {var_id!r} has invalid period_end {period_end_raw!r}")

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
