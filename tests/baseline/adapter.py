"""App-specific adapter for PAEM.

The only app-specific piece the shared ``baseline_kit`` needs: load a config,
apply an input patch, run the real Monte Carlo simulation deterministically, and
reduce the per-agent summary to flat, comparison-friendly metrics. Everything
else (directional checks, invariants, golden masters, coverage manifest) is
generic and lives in ``baseline_kit``.
"""

from __future__ import annotations

import functools
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping
from unittest.mock import patch as mock_patch

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCENARIO = REPO_ROOT / "examples" / "scenarios" / "my_first_scenario.yml"
SEED = 42

# Small but stable run for deterministic baselines (the demo scenario funds all
# three sleeves: external_pa=100, active_ext=50, internal_pa=150 / total=300).
BASE_PATCH: dict[str, Any] = {"N_SIMULATIONS": 400, "N_MONTHS": 12}

# Deterministic 12-month benchmark index (no external data file needed).
INDEX = pd.Series([0.01, -0.02, 0.015, 0.005, -0.01, 0.02, 0.01, 0.005, -0.015, 0.02, 0.01, -0.005])

# Numeric metric columns from the simulation summary table.
METRIC_COLS = [
    "terminal_AnnReturn",
    "terminal_ExcessReturn",
    "monthly_AnnVol",
    "monthly_VaR",
    "monthly_CVaR",
    "terminal_CVaR",
    "monthly_MaxDD",
    "monthly_TimeUnderWater",
    "monthly_BreachProb",
    "terminal_ShortfallProb",
    "monthly_TE",
]
_PROB_COLS = ("monthly_BreachProb", "terminal_ShortfallProb", "monthly_TimeUnderWater")


@functools.lru_cache(maxsize=1)
def _base_config():
    from pa_core.config import load_config

    return load_config(str(SCENARIO))


def base_field(name: str) -> float:
    """The loaded (post-conversion) value of a config field, for relative patches."""
    return float(getattr(_base_config(), name))


class ReadRecordingConfig:
    """Forward validated config reads, excluding its bound serialization methods.

    Install only after model validation and only for the real run_single call.
    A recorded read is evidence of access, never numerical influence.
    """

    def __init__(self, config, read_keys: set[str]):
        self._config = config
        self._read_keys = read_keys
        self._fields = set(type(config).model_fields)

    def __getattr__(self, name):
        value = getattr(self._config, name)
        if name in self._fields:
            self._read_keys.add(name)
        return value


DERIVED_ACTIVE_SHARE = "ActiveExt.extra.active_share"


@contextmanager
def _record_active_share(read_keys, derived_reads):
    """Observe the derived value only when the active-extension consumer reads it."""
    from pa_core.agents.active_ext import ActiveExtensionAgent

    original = ActiveExtensionAgent.monthly_returns

    class RecordingExtra(dict):
        def get(self, key, default=None):
            value = super().get(key, default)
            if key == "active_share" and key in self:
                if read_keys is not None:
                    read_keys.add(DERIVED_ACTIVE_SHARE)
                if derived_reads is not None:
                    derived_reads.append(value)
            return value

    def observed(agent, *args, **kwargs):
        extra = agent.extra
        agent.extra = RecordingExtra(extra)
        try:
            return original(agent, *args, **kwargs)
        finally:
            agent.extra = extra

    with mock_patch.object(ActiveExtensionAgent, "monthly_returns", observed):
        yield


def validated_config(patch: Mapping[str, Any] | None = None):
    base = _base_config()
    data = base.model_dump()
    data.update({**BASE_PATCH, **(patch or {})})
    return type(base).model_validate(data)


def run(
    patch: Mapping[str, Any] | None = None,
    *,
    read_keys: set[str] | None = None,
    derived_reads: list[float] | None = None,
) -> pd.DataFrame:
    """Run the simulation with an input patch; return the summary indexed by Agent."""
    from pa_core.facade import RunOptions, run_single

    cfg = validated_config(patch)
    observed_cfg = ReadRecordingConfig(cfg, read_keys) if read_keys is not None else cfg
    if read_keys is not None or derived_reads is not None:
        with _record_active_share(read_keys, derived_reads):
            artifacts = run_single(observed_cfg, INDEX, RunOptions(seed=SEED))
    else:
        artifacts = run_single(observed_cfg, INDEX, RunOptions(seed=SEED))
    return artifacts.summary.set_index("Agent")


def agent_names(summary: pd.DataFrame) -> list[str]:
    return [str(a) for a in summary.index]


def metric(summary: pd.DataFrame, agent_substr: str, col: str) -> float:
    """A single metric for the first agent whose name contains ``agent_substr``."""
    rows = [a for a in summary.index if agent_substr.lower() in str(a).lower()]
    if not rows:
        return float("nan")
    value = summary.loc[rows[0], col]
    return float(value) if pd.notna(value) else float("nan")


def flat_metrics(summary: pd.DataFrame) -> dict[str, float]:
    """Every (agent, numeric-metric) cell flattened to ``agent.col`` -> value.

    NaNs (e.g. tracking error for the benchmark agent) are dropped so the golden
    master is stable.
    """
    out: dict[str, float] = {}
    for agent in summary.index:
        for col in METRIC_COLS:
            if col in summary.columns:
                value = summary.loc[agent, col]
                if pd.notna(value):
                    out[f"{agent}.{col}"] = float(value)
    return out


def is_probability_col(col: str) -> bool:
    return col in _PROB_COLS
