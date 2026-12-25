"""Public config loading must distinguish absent metadata from malformed containers."""

from __future__ import annotations

from collections import UserDict
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest

from pa_core.agents import BaseAgent, ExternalPAAgent
from pa_core.agents.registry import _AGENT_MAP, build_from_config, register_agent
from pa_core.config import AgentConfig, load_config
from pa_core.data import load_index_returns
from pa_core.facade import RunOptions, run_single
from pa_core.reporting.agent_semantics import build_agent_semantics


def _config(agents: object) -> dict[str, object]:
    return {
        "N_SIMULATIONS": 10,
        "N_MONTHS": 12,
        "financing_mode": "broadcast",
        "analysis_mode": "returns",
        "risk_metrics": ["Return", "Risk", "terminal_ShortfallProb"],
        "agents": agents,
    }


def _benchmark(**updates: object) -> dict[str, object]:
    return {
        "name": "Base",
        "capital": 1000.0,
        "beta_share": 100.0,
        "alpha_share": 0.0,
        **updates,
    }


@pytest.mark.parametrize("extra", [[], (), "", False, 0, ["metadata"], "metadata"])
def test_agent_extra_rejects_non_mapping_even_when_empty(extra: object) -> None:
    with pytest.raises(ValueError, match=r"agents\[0\]\.extra must be a mapping"):
        load_config(_config([_benchmark(extra=extra)]))


@pytest.mark.parametrize("agent", [None, 42, "Base"])
def test_agent_entry_rejects_non_mapping(agent: object) -> None:
    with pytest.raises(ValueError, match=r"agents\[0\] must be a mapping"):
        load_config(_config([agent]))


@pytest.mark.parametrize("missing", ["name", "capital", "beta_share", "alpha_share"])
def test_agent_entry_reports_missing_required_key(missing: str) -> None:
    agent = _benchmark()
    del agent[missing]
    with pytest.raises(ValueError, match=rf"agents\[0\] missing keys: .*{missing}"):
        load_config(_config([agent]))


@pytest.mark.parametrize("extra", [None, {}, {"desk": "Equities", "tag": 0}])
def test_agent_extra_accepts_none_or_mapping_and_preserves_values(extra: object) -> None:
    cfg = load_config(_config([_benchmark(extra=extra)]))
    assert cfg.agents[0].extra == ({} if extra is None else extra)
    assert cfg.agents[0].capital == 1000.0
    assert cfg.agents[0].beta_share == 1.0
    assert cfg.agents[0].alpha_share == 0.0


@pytest.mark.parametrize("mapping_type", [UserDict, MappingProxyType])
@pytest.mark.parametrize("metadata", [{}, {"desk": "Equities", "tag": 0}])
def test_agent_extra_accepts_mapping_implementations(mapping_type, metadata) -> None:
    extra = mapping_type(metadata)
    cfg = load_config(_config([_benchmark(extra=extra)]))
    assert isinstance(cfg.agents[0].extra, dict)
    assert cfg.agents[0].extra == metadata
    assert cfg.agents[0].beta_share == 1.0
    assert dict(extra) == metadata


def test_agent_extra_can_be_omitted() -> None:
    cfg = load_config(_config([_benchmark()]))
    assert cfg.agents[0].extra == {}
    assert cfg.agents[0].beta_share == 1.0


def test_agent_model_instance_preserves_metadata_and_normalizes_shares() -> None:
    agent = AgentConfig(**_benchmark(extra={"desk": "Equities"}))
    cfg = load_config(_config([agent]))
    assert cfg.agents[0].name == "Base"
    assert cfg.agents[0].capital == 1000.0
    assert cfg.agents[0].beta_share == 1.0
    assert cfg.agents[0].alpha_share == 0.0
    assert cfg.agents[0].extra == {"desk": "Equities"}


def test_params_agents_generic_loads_and_runs() -> None:
    """Shipped config/params_agents_generic.yml must load cleanly and run one simulation."""
    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = repo_root / "config" / "params_agents_generic.yml"
    idx_path = repo_root / "data" / "sp500tr_fred_divyield.csv"

    cfg = load_config(cfg_path)
    non_base_capital = sum(a.capital for a in cfg.agents if a.name != "Base")
    assert non_base_capital <= cfg.total_fund_capital

    custom = next(a for a in cfg.agents if a.name == "CustomSleeve")
    assert custom.capital == pytest.approx(25.0)
    assert custom.beta_share == pytest.approx(0.08)
    assert custom.alpha_share == pytest.approx(0.02)
    assert custom.extra["active_return_volatility_target"] == pytest.approx(0.03)

    index_series = load_index_returns(idx_path)
    artifacts = run_single(cfg, index_series, RunOptions(seed=1))

    expected_sleeves = {"Base", "ExternalPA", "ActiveExt", "InternalPA", "CustomSleeve", "Total"}
    assert expected_sleeves <= set(artifacts.returns)
    assert expected_sleeves <= set(artifacts.summary["Agent"])
    for sleeve in expected_sleeves:
        arr = np.asarray(artifacts.returns[sleeve])
        assert arr.shape == (cfg.N_SIMULATIONS, cfg.N_MONTHS)
        assert np.all(np.isfinite(arr))


def test_multi_external_agents_rejected_or_supported() -> None:
    """Two external managers must either fail clearly at load_config or build and simulate."""
    base = {
        "name": "Base",
        "capital": 300.0,
        "beta_share": 0.5,
        "alpha_share": 0.5,
        "extra": {},
    }

    # Unregistered second external manager name without extra.agent_type is rejected at load_config.
    unregistered_cfg = {
        **_config(
            [
                base,
                {
                    "name": "ExternalPA",
                    "capital": 60.0,
                    "beta_share": 0.2,
                    "alpha_share": 0.0,
                    "extra": {"theta_extpa": 0.4},
                },
                {
                    "name": "ExternalPA2",
                    "capital": 40.0,
                    "beta_share": 0.1333333333,
                    "alpha_share": 0.0,
                    "extra": {"theta_extpa": 0.7},
                },
            ]
        ),
        "total_fund_capital": 300.0,
    }
    with pytest.raises(ValueError, match=r"ExternalPA2.*not a registered agent name.*agent_type"):
        load_config(unregistered_cfg)

    # Duplicate ExternalPA names are rejected at load_config.
    duplicate_cfg = {
        **_config(
            [
                base,
                {
                    "name": "ExternalPA",
                    "capital": 60.0,
                    "beta_share": 0.2,
                    "alpha_share": 0.0,
                    "extra": {"theta_extpa": 0.4},
                },
                {
                    "name": "ExternalPA",
                    "capital": 40.0,
                    "beta_share": 0.1333333333,
                    "alpha_share": 0.0,
                    "extra": {"theta_extpa": 0.7},
                },
            ]
        ),
        "total_fund_capital": 300.0,
    }
    with pytest.raises(ValueError, match=r"agent names must be unique.*ExternalPA"):
        load_config(duplicate_cfg)

    # Supported dynamic pattern: unique sleeve names with extra.agent_type="ExternalPA".
    supported_cfg = {
        **_config(
            [
                base,
                {
                    "name": "ExternalPA_ManagerA",
                    "capital": 60.0,
                    "beta_share": 0.2,
                    "alpha_share": 0.0,
                    "extra": {"agent_type": "ExternalPA", "theta_extpa": 0.25},
                },
                {
                    "name": "ExternalPA_ManagerB",
                    "capital": 60.0,
                    "beta_share": 0.2,
                    "alpha_share": 0.0,
                    "extra": {"agent_type": "ExternalPA", "theta_extpa": 0.75},
                },
            ]
        ),
        "total_fund_capital": 300.0,
        "theta_tc_decay": 0.2,
        "ext_pa_cost_per_share": 0.001,
    }
    cfg = load_config(supported_cfg)
    built = build_from_config(cfg)
    ext_agents = {a.p.name: a for a in built if isinstance(a, ExternalPAAgent)}
    assert set(ext_agents) == {"ExternalPA_ManagerA", "ExternalPA_ManagerB"}
    for agent in ext_agents.values():
        assert agent.extra["tc_decay"] == pytest.approx(0.2)
        assert agent.extra["cost_per_share"] == pytest.approx(0.001)
        assert agent.extra["alpha_mu"] == pytest.approx(float(cfg.mu_M))

    index_series = pd.Series([0.01, -0.005, 0.015, 0.008, -0.002, 0.012] * 4)
    artifacts = run_single(cfg, index_series, RunOptions(seed=7))
    assert {"ExternalPA_ManagerA", "ExternalPA_ManagerB", "Total"} <= set(artifacts.returns)
    assert not np.allclose(
        artifacts.returns["ExternalPA_ManagerA"],
        artifacts.returns["ExternalPA_ManagerB"],
    )
    expected_total = sum(
        arr for name, arr in artifacts.returns.items() if name not in ("Base", "Total")
    )
    np.testing.assert_allclose(artifacts.returns["Total"], expected_total)

    semantics = build_agent_semantics(cfg).set_index("Agent")
    assert semantics.loc["ExternalPA_ManagerA", "alpha_coeff_used"] == pytest.approx(0.05)
    assert semantics.loc["ExternalPA_ManagerB", "alpha_coeff_used"] == pytest.approx(0.15)
    assert bool(semantics.loc["ExternalPA_ManagerA", "mismatch_flag"]) is False
    assert bool(semantics.loc["ExternalPA_ManagerB", "mismatch_flag"]) is False


def test_unknown_agent_name_rejected_at_load_config() -> None:
    """General rule: any unregistered agents[].name without agent_type fails in load_config."""
    with pytest.raises(ValueError, match=r"UnknownSleeve.*not a registered agent name"):
        load_config(
            _config(
                [
                    _benchmark(),
                    {
                        "name": "UnknownSleeve",
                        "capital": 100.0,
                        "beta_share": 0.1,
                        "alpha_share": 0.0,
                        "extra": {},
                    },
                ]
            )
        )


@pytest.mark.parametrize(
    ("bad_type", "pattern"),
    [
        ("NoSuchAgent", r"unknown agent_type 'NoSuchAgent'"),
        ("", r"extra\.agent_type must be a non-empty string"),
        ("   ", r"extra\.agent_type must be a non-empty string"),
        (123, r"extra\.agent_type must be a non-empty string"),
    ],
)
def test_invalid_agent_type_rejected_at_load_config(bad_type: object, pattern: str) -> None:
    with pytest.raises(ValueError, match=pattern):
        load_config(
            _config(
                [
                    _benchmark(),
                    {
                        "name": "DynamicSleeve",
                        "capital": 100.0,
                        "beta_share": 0.1,
                        "alpha_share": 0.0,
                        "extra": {"agent_type": bad_type},
                    },
                ]
            )
        )


def test_registered_plugin_agent_loads_and_builds(monkeypatch: pytest.MonkeyPatch) -> None:
    class _TemporaryPluginAgent(BaseAgent):
        pass

    plugin_name = "TempPluginSleeve_2644"
    monkeypatch.setitem(_AGENT_MAP, plugin_name, _TemporaryPluginAgent)
    _AGENT_MAP.pop(plugin_name)
    register_agent(plugin_name, _TemporaryPluginAgent)

    cfg = load_config(
        _config(
            [
                _benchmark(),
                {
                    "name": plugin_name,
                    "capital": 100.0,
                    "beta_share": 0.1,
                    "alpha_share": 0.0,
                    "extra": {},
                },
            ]
        )
    )
    agents = build_from_config(cfg)
    assert any(isinstance(a, _TemporaryPluginAgent) and a.p.name == plugin_name for a in agents)
