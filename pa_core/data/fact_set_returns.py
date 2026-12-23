from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

_PERIOD_RETURN_ONTOLOGY = "perf.period_return"
_REQUIRED_UNIT = "ratio_per_period"
_REQUIRED_FREQUENCY = "M"


def load_fact_set_index_returns(path: str | Path, *, entity_ref: str | None = None) -> pd.Series:
    """Load monthly index returns from a fact-set/v1 JSON file."""
    source_path = Path(path)
    raw_bytes = source_path.read_bytes()
    source_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    payload = json.loads(raw_bytes)

    if payload.get("schema_version") != "fact-set/v1":
        raise ValueError(
            f"Expected schema_version 'fact-set/v1', got {payload.get('schema_version')!r}"
        )

    facts = payload.get("facts")
    if not isinstance(facts, list):
        raise ValueError("fact-set/v1 requires a 'facts' array")

    return_facts = [
        f for f in facts if isinstance(f, dict) and f.get("ontology_key") == _PERIOD_RETURN_ONTOLOGY
    ]

    entities_in_file = sorted(
        {str(f["entity_ref"]) for f in return_facts if f.get("entity_ref") is not None}
    )

    if entity_ref is None:
        if len(entities_in_file) != 1:
            found = ", ".join(entities_in_file) if entities_in_file else "(none)"
            raise ValueError(
                "fact-set index returns require exactly one entity_ref among "
                f"perf.period_return facts; found: {found}"
            )
        selected_entity = entities_in_file[0]
    else:
        selected_entity = entity_ref
        if entities_in_file and selected_entity not in entities_in_file:
            found = ", ".join(entities_in_file)
            raise ValueError(
                f"entity_ref {selected_entity!r} not among perf.period_return facts; found: {found}"
            )

    selected: list[tuple[pd.Timestamp, float, str]] = []
    for fact in return_facts:
        if fact.get("entity_ref") != selected_entity:
            continue
        unit = fact.get("unit")
        if unit != _REQUIRED_UNIT:
            raise ValueError(
                f"perf.period_return requires unit {_REQUIRED_UNIT!r}, got {unit!r} "
                f"(variable_id={fact.get('variable_id')!r})"
            )
        frequency = fact.get("frequency")
        if frequency != _REQUIRED_FREQUENCY:
            raise ValueError(
                f"perf.period_return requires frequency {_REQUIRED_FREQUENCY!r}, got {frequency!r} "
                f"(variable_id={fact.get('variable_id')!r})"
            )
        period_end_raw = fact.get("period_end")
        if not period_end_raw:
            raise ValueError(
                f"perf.period_return requires period_end (variable_id={fact.get('variable_id')!r})"
            )
        period_end = pd.Timestamp(period_end_raw)
        value = fact.get("value")
        if value is None:
            raise ValueError(
                f"perf.period_return requires numeric value (variable_id={fact.get('variable_id')!r})"
            )
        variable_id = fact.get("variable_id")
        if not variable_id:
            raise ValueError("perf.period_return facts require variable_id")
        selected.append((period_end, float(value), str(variable_id)))

    if not selected:
        raise ValueError(f"No perf.period_return facts found for entity_ref {selected_entity!r}")

    # File order is not guaranteed; sort so index, values, and fact_refs are chronological.
    selected.sort(key=lambda row: row[0])
    period_ends = [row[0] for row in selected]
    if len(period_ends) != len(set(period_ends)):
        raise ValueError("Duplicate period_end among perf.period_return facts")

    index = pd.DatetimeIndex(period_ends)
    values = [row[1] for row in selected]
    fact_refs = [row[2] for row in selected]

    series = pd.Series(values, index=index, dtype=float, name=selected_entity)
    series.attrs["frequency"] = "monthly"
    series.attrs["source_path"] = str(source_path)
    series.attrs["source_sha256"] = source_sha256
    series.attrs["fact_refs"] = fact_refs
    return series
