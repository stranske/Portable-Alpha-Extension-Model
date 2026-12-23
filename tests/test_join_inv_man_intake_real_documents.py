"""Interop join PR1R: real FRTIB C Fund returns from Inv-Man-Intake."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from pa_core.data import load_fact_set_index_returns
from pa_core.sim.metrics import (
    annualised_return,
    annualised_vol,
    max_cumulative_sum_drawdown,
)

_ROOT = Path(__file__).resolve().parents[1]
_FIXTURE_DIR = _ROOT / "tests" / "fixtures" / "upstream" / "inv-man-intake-real-documents-returns"
_FACTS_PATH = _FIXTURE_DIR / "facts.json"
_PINS_PATH = _ROOT / "tests" / "fixtures" / "upstream" / "PINS.json"
_JOINS_PATH = _ROOT / "interop" / "joins.json"
_PIN_NAME = "inv-man-intake-real-documents-returns"


def _load_pin() -> dict[str, object]:
    payload = json.loads(_PINS_PATH.read_text(encoding="utf-8"))
    pins = payload["pins"]
    assert isinstance(pins, list)
    for entry in pins:
        if isinstance(entry, dict) and entry.get("name") == _PIN_NAME:
            return entry
    raise AssertionError(f"pin {_PIN_NAME!r} not found in {_PINS_PATH}")


def test_real_documents_give_published_c_fund_index_returns() -> None:
    series = load_fact_set_index_returns(_FACTS_PATH)

    assert len(series) == 12
    assert series.index[0] == pd.Timestamp("2025-05-31")
    assert series.index[-1] == pd.Timestamp("2026-04-30")
    assert series.loc[pd.Timestamp("2026-04-30")] == pytest.approx(0.1049)
    assert series.loc[pd.Timestamp("2026-03-31")] == pytest.approx(-0.0498)

    values = series.values.reshape(1, -1)
    assert annualised_return(values) == pytest.approx(0.3102503394, abs=1e-9)
    assert annualised_vol(values) == pytest.approx(0.1341427293, abs=1e-9)
    assert max_cumulative_sum_drawdown(values) == pytest.approx(-0.0570215200, abs=1e-9)


def test_real_document_facts_match_pins() -> None:
    pin = _load_pin()
    files = pin["files"]
    assert isinstance(files, dict)
    expected_sha = files["facts.json"]
    assert isinstance(expected_sha, str)

    facts_bytes = _FACTS_PATH.read_bytes()
    assert len(facts_bytes) == 19225
    actual_sha = hashlib.sha256(facts_bytes).hexdigest()
    assert actual_sha == expected_sha

    series = load_fact_set_index_returns(_FACTS_PATH)
    fact_refs = series.attrs["fact_refs"]
    assert len(fact_refs) == 12
    assert len(set(fact_refs)) == 12


def test_joins_declare_pr1r() -> None:
    payload = json.loads(_JOINS_PATH.read_text(encoding="utf-8"))
    joins = payload["joins"]
    assert isinstance(joins, list)
    ids = [entry["id"] for entry in joins if isinstance(entry, dict)]
    assert ids == ["PR1R"]
    assert joins[0] == {
        "id": "PR1R",
        "stage": "real_documents",
        "upstream": "stranske/Inv-Man-Intake",
        "test": (
            "tests/test_join_inv_man_intake_real_documents.py"
            "::test_real_documents_give_published_c_fund_index_returns"
        ),
    }
