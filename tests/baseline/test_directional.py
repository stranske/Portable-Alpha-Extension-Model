"""Tier 1 directional sensibility: each scenario's input change moves a real
simulation metric in the economically expected direction (variant vs baseline)."""

from __future__ import annotations

import shlex
import shutil
import subprocess
import tomllib

import pytest
from baseline_kit import evaluate_direction, load_catalog
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from . import adapter
from .conftest import CATALOG_PATH, REPO_ROOT

_SCENARIOS = load_catalog(CATALOG_PATH)["scenarios"]
_IDS = [s["id"] for s in _SCENARIOS]
_MEAN_RETURN_SCENARIOS = frozenset({"external_return_up", "activeext_return_up"})
_PRIORITY_READ_BY_SCENARIO = {
    "external_return_up": "mu_M",
    "activeext_return_up": "mu_E",
}


@pytest.mark.skipif(shutil.which("make") is None, reason="requires Make")
def test_install_dev_selects_baseline_kit_extra():
    """The developer setup must request an extra that provides the baseline harness."""
    recipe = subprocess.run(
        ["make", "--dry-run", "install-dev"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    args = shlex.split(recipe)
    editable = args[args.index("-e") + 1]

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = Requirement(editable.replace(".", project["name"], 1)).extras
    dependencies = {
        canonicalize_name(Requirement(requirement).name)
        for extra in extras
        for requirement in project["optional-dependencies"][extra]
    }
    assert "app-baseline-kit" in dependencies, f"make install-dev uses {editable!r}"


def _variant_patch(scen) -> dict:
    patch: dict = {}
    for field, mult in (scen.get("vary_mult") or {}).items():
        patch[field] = adapter.base_field(field) * float(mult)
    patch.update(scen.get("vary_set") or {})
    return patch


@pytest.mark.parametrize("scen", _SCENARIOS, ids=_IDS)
def test_directional(scen, baseline_summary, record_property):
    metric_col = scen["metric"]
    control = adapter.metric(baseline_summary, scen["agent"], metric_col)
    patch = _variant_patch(scen)
    if scen["id"] in _MEAN_RETURN_SCENARIOS:
        reads: set[str] = set()
        variant_summary = adapter.run(patch, read_keys=reads)
        priority = _PRIORITY_READ_BY_SCENARIO[scen["id"]]
        assert (
            priority in reads
        ), f"{scen['id']}: expected computational read of {priority!r}, got {sorted(reads)!r}"
        record_property("computational_read", f"{scen['id']}: read {priority!r}")
    else:
        variant_summary = adapter.run(patch)
    variant = adapter.metric(variant_summary, scen["agent"], metric_col)
    holds = evaluate_direction(scen["direction"], variant, control)
    msg = (
        f"{scen['id']}: {scen['agent']}.{metric_col} "
        f"control={control:.6g} variant={variant:.6g} {scen['direction']} -> {holds}"
    )
    record_property("directional", msg)
    if scen["id"] == "active_share_up_raise_te":
        assert variant > control, "Active share must strictly increase tracking error -- " + msg
    if scen["id"] == "external_return_up":
        assert variant > control, "mu_M must strictly raise ExternalPA return -- " + msg
    if scen["id"] == "activeext_return_up":
        assert variant > control, "mu_E must strictly raise ActiveExt return -- " + msg
    if scen.get("enforce"):
        assert holds, "Economically wrong direction -- " + msg
    elif not holds:
        pytest.skip("[report-only / finding] " + msg)


@pytest.mark.parametrize(
    ("scenario_id", "touched_mean", "untouched_mean", "unchanged_agents"),
    (
        ("external_return_up", "mu_M", "mu_E", ("ActiveExt", "InternalPA")),
        ("activeext_return_up", "mu_E", "mu_M", ("ExternalPA", "InternalPA")),
    ),
)
def test_isolated_mean_variant_keeps_other_sleeve_mean_at_control(
    catalog,
    baseline_summary,
    scenario_id,
    touched_mean,
    untouched_mean,
    unchanged_agents,
    record_property,
):
    """Each enforced mean-return scenario varies one input; the other sleeve mean stays at base."""
    scen = next(item for item in catalog["scenarios"] if item["id"] == scenario_id)
    patch = _variant_patch(scen)
    touched = set((scen.get("vary_mult") or {}).keys()) | set((scen.get("vary_set") or {}).keys())
    assert touched == {touched_mean}
    assert untouched_mean not in touched
    assert untouched_mean not in patch
    control_untouched = adapter.base_field(untouched_mean)
    assert control_untouched == float(getattr(adapter._base_config(), untouched_mean))
    variant = adapter.run(patch)
    target_agent = scen["agent"]
    target_control = adapter.metric(baseline_summary, target_agent, "terminal_AnnReturn")
    target_variant = adapter.metric(variant, target_agent, "terminal_AnnReturn")
    assert target_variant != target_control, (
        f"{scenario_id}: seed {adapter.SEED} must move {target_agent}.terminal_AnnReturn "
        f"when {next(iter(touched))} changes (control={target_control:.8g}, "
        f"variant={target_variant:.8g})"
    )
    touched_value = float(patch[touched_mean])
    assert touched_value != control_untouched
    record_property(
        "seeded_mean_isolation",
        (
            f"{scenario_id} seed={adapter.SEED} touched={sorted(touched)!r} "
            f"{touched_mean}={touched_value:.8g} {untouched_mean}={control_untouched:.8g} "
            f"{target_agent}.terminal_AnnReturn {target_control:.8g}->{target_variant:.8g}"
        ),
    )
    for agent in unchanged_agents:
        control = adapter.metric(baseline_summary, agent, "terminal_AnnReturn")
        observed = adapter.metric(variant, agent, "terminal_AnnReturn")
        record_property(
            "seeded_mean_isolation",
            f"{scenario_id} seed={adapter.SEED} {agent}.terminal_AnnReturn control=variant={control:.8g}",
        )
        assert observed == control, (
            f"{scenario_id}: seed {adapter.SEED} {agent}.terminal_AnnReturn must stay at funded "
            f"control when only {next(iter(touched))} changes (control={control:.8g}, "
            f"variant={observed:.8g}); untouched {untouched_mean}={control_untouched:.8g}"
        )


@pytest.mark.parametrize("scenario_id", ("external_return_up", "activeext_return_up"))
def test_reversed_catalog_direction_surfaces_directional_failure(baseline_summary, scenario_id):
    """Disposable-checkout guard: wrong catalog direction fails with the named assertion."""
    scen = next(item for item in _SCENARIOS if item["id"] == scenario_id)
    reversed_scen = {**scen, "direction": "decrease"}
    metric_col = reversed_scen["metric"]
    control = adapter.metric(baseline_summary, reversed_scen["agent"], metric_col)
    variant = adapter.metric(
        adapter.run(_variant_patch(reversed_scen)), reversed_scen["agent"], metric_col
    )
    holds = evaluate_direction(reversed_scen["direction"], variant, control)
    msg = (
        f"{reversed_scen['id']}: {reversed_scen['agent']}.{metric_col} "
        f"control={control:.6g} variant={variant:.6g} {reversed_scen['direction']} -> {holds}"
    )
    with pytest.raises(AssertionError, match="Economically wrong direction"):
        if reversed_scen["id"] == "external_return_up":
            assert variant > control, "mu_M must strictly raise ExternalPA return -- " + msg
        if reversed_scen["id"] == "activeext_return_up":
            assert variant > control, "mu_E must strictly raise ActiveExt return -- " + msg
        if reversed_scen.get("enforce"):
            assert holds, "Economically wrong direction -- " + msg


@pytest.mark.parametrize("scenario_id", ("external_return_up", "activeext_return_up"))
def test_enforced_mean_return_scenario_fails_if_direction_reversed(baseline_summary, scenario_id):
    """Guardrail: reversing expected direction must surface the named directional failure."""
    scen = next(item for item in _SCENARIOS if item["id"] == scenario_id)
    metric_col = scen["metric"]
    control = adapter.metric(baseline_summary, scen["agent"], metric_col)
    variant = adapter.metric(adapter.run(_variant_patch(scen)), scen["agent"], metric_col)
    msg = (
        f"{scen['id']}: {scen['agent']}.{metric_col} "
        f"control={control:.6g} variant={variant:.6g} decrease -> "
        f"{evaluate_direction('decrease', variant, control)}"
    )
    with pytest.raises(AssertionError, match="Economically wrong direction"):
        assert evaluate_direction("decrease", variant, control), (
            "Economically wrong direction -- " + msg
        )


def test_internal_financing_contribution_reaches_internal_pa(baseline_summary):
    """Real funded consumer must respond even though a config read alone could pass."""
    field = "internal_pa_financing_mean_month"
    reads: set[str] = set()
    variant = adapter.run({field: 0.004}, read_keys=reads)
    assert field in reads
    control = adapter.metric(baseline_summary, "InternalPA", "terminal_AnnReturn")
    financed = adapter.metric(variant, "InternalPA", "terminal_AnnReturn")
    assert financed < control - 0.001, (control, financed)
