"""Emit a reference sleeve study as dictionary facts for interop Level 2."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

from pa_core.config import load_config
from pa_core.data import load_fact_set_index_returns
from pa_core.facade import RunOptions, run_single

REPO = "stranske/Portable-Alpha-Extension-Model"
TOOL = "pa-sleeve-facts"
GITHUB_ISSUE = "stranske/Portable-Alpha-Extension-Model#2680"
PRODUCER = REPO
DICTIONARY_VERSION = "1"
MEDIA_TYPE = "application/json"
INDEX_REL = "inputs/index-facts.json"
FACTS_REL = "facts.json"
FALLBACK_VERSION = "0.0.0"

_METRICS: tuple[tuple[str, str, str], ...] = (
    ("terminal_AnnReturn", "sim.annual_return", "ratio_per_year"),
    ("monthly_AnnVol", "sim.annual_volatility", "ratio_per_year"),
    ("monthly_MaxDD", "sim.max_drawdown", "ratio"),
)

_ENTITY_KEY_SEGMENT_RE = re.compile(r"[^a-z0-9]+")


def _tool_version() -> str:
    try:
        return metadata.version("portable-alpha-extension-model")
    except metadata.PackageNotFoundError:
        return FALLBACK_VERSION


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _entity_key_segment(display_name: str) -> str:
    segment = _ENTITY_KEY_SEGMENT_RE.sub("_", display_name.lower()).strip("_")
    if not segment or not segment[0].isalnum():
        raise ValueError(
            f"agent display name {display_name!r} does not encode to a valid entity key segment"
        )
    return segment


def _agent_entity_key_segments(agent_names: list[str]) -> dict[str, str]:
    base_by_name = {name: _entity_key_segment(name) for name in agent_names}
    names_by_base: dict[str, list[str]] = {}
    for name, base in base_by_name.items():
        names_by_base.setdefault(base, []).append(name)
    segments: dict[str, str] = {}
    for name in agent_names:
        base = base_by_name[name]
        if len(names_by_base[base]) > 1:
            suffix = _sha256_hex(name.encode("utf-8"))[:8]
            segment = f"{base}_{suffix}"
        else:
            segment = base
        segments[name] = segment
    seen: dict[str, str] = {}
    for name in agent_names:
        segment = segments[name]
        if segment in seen and seen[segment] != name:
            suffix = _sha256_hex(name.encode("utf-8"))[:8]
            segments[name] = f"{segments[name]}_{suffix}"
        else:
            seen[segment] = name
    return segments


def _variable_id(
    *,
    entity_ref: str,
    ontology_key: str,
    config_sha256: str,
    seed: int,
    index_sha256: str,
) -> str:
    payload = f"{entity_ref}|{ontology_key}|{config_sha256}|{seed}|{index_sha256}"
    return f"var:{_sha256_hex(payload.encode('utf-8'))}"


def _metric_value(column: str, raw: float) -> float:
    if column == "monthly_MaxDD":
        return -float(raw)
    return float(raw)


def _build_fact(
    *,
    entity_ref: str,
    ontology_key: str,
    unit: str,
    value: float,
    config_sha256: str,
    seed: int,
    n_simulations: int,
    n_months: int,
    index_sha256: str,
    fact_refs: list[str],
    n_index_facts: int,
) -> dict[str, Any]:
    variable_id = _variable_id(
        entity_ref=entity_ref,
        ontology_key=ontology_key,
        config_sha256=config_sha256,
        seed=seed,
        index_sha256=index_sha256,
    )
    excerpt = (
        f"{ontology_key} simulated by pa_core.interop.sleeve_facts "
        f"from {n_index_facts} perf.period_return facts"
    )
    return {
        "schema_version": "tracked-variable/v1",
        "variable_id": variable_id,
        "ontology_key": ontology_key,
        "entity_ref": entity_ref,
        "document_id": f"document:{index_sha256}",
        "frequency": "M",
        "simulation": {
            "config_sha256": config_sha256,
            "seed": seed,
            "n_simulations": n_simulations,
            "n_months": n_months,
        },
        "value": value,
        "unit": unit,
        "status": "asserted",
        "provenance": {
            "document": {"source_id": index_sha256},
            "mirror": {},
        },
        "evidence": {
            "schema_version": "evidence-object/v1",
            "evidence_id": f"ev:{variable_id}",
            "fact_ref": variable_id,
            "source_id": index_sha256,
            "method": "computed",
            "excerpt": excerpt,
            "locator": {"fact_refs": fact_refs},
        },
    }


def _artifact_entry(run_dir: Path, artifact_id: str, rel_path: str, kind: str) -> dict[str, Any]:
    data = (run_dir / rel_path).read_bytes()
    return {
        "artifact_id": artifact_id,
        "name": Path(rel_path).name,
        "kind": kind,
        "path": rel_path,
        "sha256": _sha256_hex(data),
        "bytes": len(data),
        "media_type": MEDIA_TYPE,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def emit_sleeve_facts(
    *,
    config_path: Path,
    index_facts_path: Path,
    seed: int,
    out_dir: Path,
) -> None:
    config_bytes = config_path.read_bytes()
    config_sha256 = _sha256_hex(config_bytes)
    cfg = load_config(config_path)
    index_series = load_fact_set_index_returns(index_facts_path)
    fact_refs = index_series.attrs.get("fact_refs")
    if not isinstance(fact_refs, list) or not fact_refs:
        raise ValueError("index series is missing attrs['fact_refs']")

    out_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    index_dest = inputs_dir / "index-facts.json"
    shutil.copy2(index_facts_path, index_dest)
    index_sha256 = _sha256_hex(index_dest.read_bytes())

    sim_started = time.perf_counter()
    artifacts = run_single(cfg, index_series, RunOptions(seed=seed))
    wall_ms = (time.perf_counter() - sim_started) * 1000.0
    summary = artifacts.summary
    n_index_facts = len(fact_refs)

    agent_names = [str(row["Agent"]) for _, row in summary.iterrows()]
    entity_key_by_agent = _agent_entity_key_segments(agent_names)

    facts: list[dict[str, Any]] = []
    for _, row in summary.iterrows():
        agent_name = str(row["Agent"])
        entity_key = entity_key_by_agent[agent_name]
        entity_ref = f"portfolio:reference_sleeve_study.{entity_key}"
        for column, ontology_key, unit in _METRICS:
            value = _metric_value(column, float(row[column]))
            facts.append(
                _build_fact(
                    entity_ref=entity_ref,
                    ontology_key=ontology_key,
                    unit=unit,
                    value=value,
                    config_sha256=config_sha256,
                    seed=seed,
                    n_simulations=int(cfg.N_SIMULATIONS),
                    n_months=int(cfg.N_MONTHS),
                    index_sha256=index_sha256,
                    fact_refs=list(fact_refs),
                    n_index_facts=n_index_facts,
                )
            )
        print(f"{agent_name}")

    fact_set = {
        "schema_version": "fact-set/v1",
        "producer": PRODUCER,
        "dictionary_version": DICTIONARY_VERSION,
        "facts": facts,
    }
    facts_path = out_dir / FACTS_REL
    _write_json(facts_path, fact_set)

    run_id = f"sha256:{_sha256_hex(facts_path.read_bytes())}"
    recorded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_artifacts = (
        ("facts-set", FACTS_REL, "tracked_variables"),
        ("index-input", INDEX_REL, "data"),
    )
    run = {
        "schema_version": "run-contract/v1",
        "repo": REPO,
        "tool": TOOL,
        "run_id": run_id,
        "status": "success",
        "github_issue": GITHUB_ISSUE,
        "actor": {
            "kind": "ci",
            "id": "reference-run",
            "intent": "interop sleeve reference study",
        },
        "inputs": {"validated": True, "refs": [], "summary": {}},
        "outputs": {
            "artifact_ids": [artifact_id for artifact_id, _, _ in manifest_artifacts],
            "manifest_ref": "artifact:manifest.json",
        },
        "provenance": {
            "tool_version": _tool_version(),
            "git_sha": None,
            "python_version": platform.python_version(),
            "platform": sys.platform,
        },
        "warnings": [],
        "cost": {
            "usd": None,
            "input_tokens": 0,
            "output_tokens": 0,
        },
        "latency": {"wall_ms": wall_ms},
        "evidence_refs": [],
        "identity_refs": [],
        "recorded_at": recorded_at,
    }
    manifest = {
        "schema_version": "artifact-manifest/v1",
        "run_id": run_id,
        "tool": TOOL,
        "git_sha": None,
        "created_at": recorded_at,
        "artifacts": [
            _artifact_entry(out_dir, artifact_id, rel, kind)
            for artifact_id, rel, kind in manifest_artifacts
        ],
    }
    _write_json(out_dir / "run.json", run)
    _write_json(out_dir / "manifest.json", manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML simulation config")
    parser.add_argument("--index-facts", type=Path, required=True, help="fact-set/v1 index input")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    parser.add_argument("--out", type=Path, required=True, help="Output run directory")
    args = parser.parse_args(argv)
    emit_sleeve_facts(
        config_path=args.config,
        index_facts_path=args.index_facts,
        seed=args.seed,
        out_dir=args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
