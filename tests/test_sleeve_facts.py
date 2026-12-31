"""Tests for interop sleeve fact emission (issue #2680)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pa_core.config import load_config
from pa_core.data import load_fact_set_index_returns
from pa_core.facade import RunOptions, run_single
from pa_core.interop.sleeve_facts import (
    _agent_entity_key_segments,
    _entity_key_segment,
)
from pa_core.interop.sleeve_facts import main as sleeve_facts_main
from scripts import validate_run_contract as vrc

_ROOT = Path(__file__).resolve().parents[1]
_CONFIG = _ROOT / "interop" / "reference_sleeve_study.yml"
_INDEX_FACTS = (
    _ROOT
    / "tests"
    / "fixtures"
    / "upstream"
    / "inv-man-intake-real-documents-returns"
    / "facts.json"
)
_SCHEMA_DIR = _ROOT / "docs" / "contracts" / "schemas"
_DICTIONARY = _ROOT / "docs" / "contracts" / "dictionary" / "terms.json"
_SEED = 42

_ONTOLOGY_BY_COLUMN = {
    "terminal_AnnReturn": "sim.annual_return",
    "monthly_AnnVol": "sim.annual_volatility",
    "monthly_MaxDD": "sim.max_drawdown",
}


def _emit(out_dir: Path) -> None:
    rc = sleeve_facts_main(
        [
            "--config",
            str(_CONFIG),
            "--index-facts",
            str(_INDEX_FACTS),
            "--seed",
            str(_SEED),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0


def _expected_summary() -> dict[str, dict[str, float]]:
    cfg = load_config(_CONFIG)
    index = load_fact_set_index_returns(_INDEX_FACTS)
    summary = run_single(cfg, index, RunOptions(seed=_SEED)).summary
    out: dict[str, dict[str, float]] = {}
    for _, row in summary.iterrows():
        agent = str(row["Agent"])
        out[agent] = {
            "terminal_AnnReturn": float(row["terminal_AnnReturn"]),
            "monthly_AnnVol": float(row["monthly_AnnVol"]),
            "monthly_MaxDD": float(row["monthly_MaxDD"]),
        }
    return out


def test_entity_key_segment_replaces_punctuation_and_strips_edges() -> None:
    assert _entity_key_segment("A-B") == "a_b"
    assert _entity_key_segment("  foo.bar!!  ") == "foo_bar"


def test_entity_key_segment_rejects_non_alphanumeric_leaders() -> None:
    with pytest.raises(ValueError, match="does not encode"):
        _entity_key_segment("---")
    with pytest.raises(ValueError, match="does not encode"):
        _entity_key_segment("___")


def test_agent_entity_key_segments_distinct_for_colliding_normalized_names() -> None:
    names = ["A-B", "A B", "a_b_77101aaa", "a_b_77101aaa_2e8df457"]
    segments = _agent_entity_key_segments(names)
    values = [segments[n] for n in names]
    assert len(values) == len(set(values))


def test_agent_entity_key_segments_distinct_for_accepted_builtin_style_names() -> None:
    names = ["Bonds", "Equities", "Multi-Asset"]
    segments = _agent_entity_key_segments(names)
    assert len(segments) == len(names)
    assert len(set(segments.values())) == len(names)


def test_sleeve_facts_validate_against_the_synced_contract(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    _emit(out_dir)
    facts_path = out_dir / "facts.json"
    report = vrc.validate_fact_sets(
        paths=[facts_path],
        schema_dir=_SCHEMA_DIR,
        dictionary_path=_DICTIONARY,
    )
    assert report.conformant, [v.message for v in report.violations]


def test_sleeve_facts_match_the_summary_table(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    _emit(out_dir)
    payload = json.loads((out_dir / "facts.json").read_text(encoding="utf-8"))
    facts = payload["facts"]
    assert isinstance(facts, list)

    index = load_fact_set_index_returns(_INDEX_FACTS)
    expected_refs = index.attrs["fact_refs"]
    assert len(expected_refs) == 12

    summary_by_agent = _expected_summary()
    by_agent: dict[str, list[dict[str, object]]] = {}
    for fact in facts:
        assert isinstance(fact, dict)
        entity_ref = str(fact["entity_ref"])
        agent_key = entity_ref.rsplit(".", maxsplit=1)[-1]
        by_agent.setdefault(agent_key, []).append(fact)

    for agent, expected in summary_by_agent.items():
        agent_facts = by_agent[agent.lower()]
        assert len(agent_facts) == 3
        for fact in agent_facts:
            ontology = fact["ontology_key"]
            column = next(col for col, key in _ONTOLOGY_BY_COLUMN.items() if key == ontology)
            raw = expected[column]
            expected_value = -raw if column == "monthly_MaxDD" else raw
            assert fact["value"] == pytest.approx(expected_value)
            if column == "monthly_MaxDD":
                assert float(fact["value"]) >= 0
            locator = fact["evidence"]["locator"]
            assert locator["fact_refs"] == expected_refs


def test_same_seed_gives_identical_facts(tmp_path: Path) -> None:
    out1 = tmp_path / "run-1"
    out2 = tmp_path / "run-2"
    _emit(out1)
    _emit(out2)
    assert (out1 / "facts.json").read_bytes() == (out2 / "facts.json").read_bytes()


def test_sleeve_facts_default_seed_matches_explicit_seed_42(tmp_path: Path) -> None:
    explicit = tmp_path / "explicit"
    default = tmp_path / "default"
    _emit(explicit)
    rc = sleeve_facts_main(
        [
            "--config",
            str(_CONFIG),
            "--index-facts",
            str(_INDEX_FACTS),
            "--out",
            str(default),
        ]
    )
    assert rc == 0
    assert (default / "facts.json").read_bytes() == (explicit / "facts.json").read_bytes()


def test_reference_run_grades_level_2() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_ROOT / "scripts" / "interop_self_check.py"),
            "--producer",
            str(_ROOT / "interop" / "producer.json"),
            "--json",
        ],
        cwd=_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["level"] == "2"
