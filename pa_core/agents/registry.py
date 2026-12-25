from __future__ import annotations

from importlib.metadata import entry_points
from typing import Any, Iterable, List, Mapping, Type

from ..config import ModelConfig
from ..validators import calculate_margin_requirement
from .active_ext import ActiveExtensionAgent
from .base import BaseAgent
from .external_pa import ExternalPAAgent
from .internal_beta import InternalBetaAgent
from .internal_pa import InternalPAAgent
from .types import Agent, AgentParams

_AGENT_MAP: dict[str, Type[Agent]] = {
    "Base": BaseAgent,
    "ExternalPA": ExternalPAAgent,
    "ActiveExt": ActiveExtensionAgent,
    "InternalBeta": InternalBetaAgent,
    "InternalPA": InternalPAAgent,
    "CustomSleeve": BaseAgent,
}


def register_agent(name: str, cls: Type[Agent]) -> None:
    """Register ``cls`` under ``name`` for agent construction."""
    if name in _AGENT_MAP:
        raise KeyError(f"Agent already registered: {name}")
    _AGENT_MAP[name] = cls


def registered_agent_names() -> tuple[str, ...]:
    """Return sorted names of all currently registered agent types."""
    return tuple(sorted(_AGENT_MAP))


def resolve_agent_type(name: str, extra: Mapping[str, Any] | None = None) -> str:
    """Return the registry type key for an agent entry.

    By default the registry looks up ``name``. To instantiate multiple sleeves
    of the same built-in class (for example, two external PA managers with
    distinct sleeve names and ``theta_extpa`` settings), give each sleeve a
    unique ``name`` and set ``extra={"agent_type": "ExternalPA", ...}``.
    """
    if extra is not None and "agent_type" in extra and extra["agent_type"] is not None:
        raw_type = extra["agent_type"]
        if not isinstance(raw_type, str) or not raw_type.strip():
            raise ValueError(
                f"agent '{name}' extra.agent_type must be a non-empty string; got {raw_type!r}"
            )
        return raw_type.strip()
    return name


def resolve_agent_class(name: str, extra: Mapping[str, Any] | None = None) -> Type[Agent]:
    """Resolve the concrete :class:`Agent` subclass for an agent entry."""
    agent_type = resolve_agent_type(name, extra)
    cls = _AGENT_MAP.get(agent_type)
    if cls is None:
        if agent_type != name:
            raise KeyError(f"Unknown agent type '{agent_type}' for agent '{name}'")
        raise KeyError(f"Unknown agent name: {name}")
    return cls


def load_plugins() -> None:
    """Load third-party agent plugins via entry points."""
    for ep in entry_points(group="pa_core.agents"):
        register_agent(ep.name, ep.load())


# Load any agent plugins on import
load_plugins()


def build_all(params_list: Iterable[AgentParams]) -> List[Agent]:
    """Instantiate agents from a list of AgentParams."""
    agents: List[Agent] = []
    for p in params_list:
        cls = resolve_agent_class(p.name, p.extra_args)
        agents.append(cls(p))
    return agents


def build_from_config(cfg: ModelConfig) -> List[Agent]:
    """Instantiate agents based on ``ModelConfig`` values.

    Multiple sleeves of the same underlying class (such as two external PA
    managers with distinct ``theta_extpa`` values) are supported via dynamic
    named sleeves: assign each entry a unique ``agents[].name`` and set
    ``extra.agent_type`` to a registered agent type (for example,
    ``extra: {agent_type: ExternalPA, theta_extpa: 0.6}``). Each sleeve keeps
    its unique ``name`` in simulation outputs while inheriting the resolved
    class's return formula, alpha/financing streams, and diminishing-returns
    controls. Unregistered names without a valid ``extra.agent_type`` are
    rejected during config validation (``load_config`` / ``ModelConfig``).
    """
    total_cap = cfg.total_fund_capital

    params: list[AgentParams] = []
    for agent in cfg.agents:
        if isinstance(agent, dict):
            name = agent["name"]
            capital = agent["capital"]
            beta_share = agent["beta_share"]
            alpha_share = agent["alpha_share"]
            extra = agent.get("extra", {})
        else:
            name = agent.name
            capital = agent.capital
            beta_share = agent.beta_share
            alpha_share = agent.alpha_share
            extra = agent.extra
        agent_type = resolve_agent_type(name, extra)
        # Thread the (monthly) alpha mean and transfer-coefficient/cost controls into
        # the sleeves whose alpha lever supports diminishing returns (issue #1924).
        # cfg.mu_E / cfg.mu_M are already normalised to monthly by ModelConfig.
        if agent_type == "ActiveExt":
            extra = {
                **extra,
                "alpha_mu": float(cfg.mu_E),
                "tc_decay": float(cfg.active_share_tc_decay),
                "cost_per_share": float(cfg.active_ext_cost_per_share),
            }
        elif agent_type == "ExternalPA":
            extra = {
                **extra,
                "alpha_mu": float(cfg.mu_M),
                "tc_decay": float(cfg.theta_tc_decay),
                "cost_per_share": float(cfg.ext_pa_cost_per_share),
            }
        params.append(
            AgentParams(
                name,
                capital,
                beta_share,
                alpha_share,
                extra,
            )
        )

    margin_requirement = calculate_margin_requirement(
        reference_sigma=cfg.reference_sigma,
        volatility_multiple=cfg.volatility_multiple,
        total_capital=total_cap,
        financing_model=cfg.financing_model,
        schedule_path=cfg.financing_schedule_path,
        term_months=cfg.financing_term_months,
    )
    # InternalBeta here represents margin-backed capital, not attribution leftovers
    # (see docs/UserGuide.md "Sleeve Attribution Methodology" for InternalBeta vs UnexplainedBeta).
    if margin_requirement > 0 and not any(p.name == "InternalBeta" for p in params):
        params.append(
            AgentParams(
                "InternalBeta",
                margin_requirement,
                margin_requirement / total_cap,
                0.0,
                {},
            )
        )

    return build_all(params)
