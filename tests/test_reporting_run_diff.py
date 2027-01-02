from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pa_core.reporting.run_diff import build_run_diff, should_build_run_diff


def _seed42_reversed_theta_extpa_summaries() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    from pa_core.config import ModelConfig, SweepConfig, SweepParameter
    from pa_core.data import load_index_returns
    from pa_core.reporting.sweep_excel import consolidate_sweep_summary
    from pa_core.sweep import SweepRunner

    repo_root = Path(__file__).resolve().parents[1]
    idx_series = load_index_returns(str(repo_root / "data" / "sp500tr_fred_divyield.csv"))
    base_kwargs: dict[str, object] = {
        "N_SIMULATIONS": 100,
        "N_MONTHS": 24,
        "financing_mode": "broadcast",
        "external_pa_capital": 400.0,
        "internal_pa_capital": 600.0,
        "active_ext_capital": 0.0,
    }
    cfg_forward = ModelConfig(
        **base_kwargs,
        sweep=SweepConfig(
            method="grid",
            parameters={"theta_extpa": SweepParameter(values=[0.0, 1.0])},
        ),
    )
    cfg_reversed = ModelConfig(
        **base_kwargs,
        sweep=SweepConfig(
            method="grid",
            parameters={"theta_extpa": SweepParameter(values=[1.0, 0.0])},
        ),
    )
    current_summary = consolidate_sweep_summary(SweepRunner(cfg_forward, idx_series, seed=42).run())
    prior_summary = consolidate_sweep_summary(SweepRunner(cfg_reversed, idx_series, seed=42).run())
    current_manifest = {
        "seed": 42,
        "config": {
            "sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [0.0, 1.0]}}}
        },
    }
    prior_manifest = {
        "seed": 42,
        "config": {
            "sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [1.0, 0.0]}}}
        },
    }
    return current_summary, prior_summary, current_manifest, prior_manifest


def _parameterized_sweep_summary(
    points: list[tuple[str, dict[str, object], float, float]],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for combo, params, te, cvar in points:
        rows.append(
            {
                "Agent": "Base",
                "Combination": combo,
                **params,
                "monthly_TE": 0.0,
                "monthly_CVaR": -0.02,
            }
        )
        rows.append(
            {
                "Agent": "Total",
                "Combination": combo,
                **params,
                "monthly_TE": te,
                "monthly_CVaR": cvar,
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("prev_manifest", "prev_summary", "expected"),
    [
        (None, None, False),
        (None, pd.DataFrame(), False),
        ({"seed": 1}, None, True),
        (None, pd.DataFrame({"terminal_AnnReturn": [0.01]}), True),
    ],
)
def test_should_build_run_diff(prev_manifest, prev_summary, expected) -> None:
    assert should_build_run_diff(prev_manifest, prev_summary) is expected


def test_build_run_diff_config_and_metrics() -> None:
    current_manifest = {"config": {"a": 1, "b": 2}}
    previous_manifest = {"config": {"a": 1, "b": 1, "c": 3}}

    current_summary = pd.DataFrame(
        {"terminal_AnnReturn": [0.05], "monthly_AnnVol": [0.1], "Label": ["current"]}
    )
    previous_summary = pd.DataFrame(
        {"terminal_AnnReturn": [0.04], "monthly_AnnVol": [0.12], "Label": ["previous"]}
    )

    cfg_diff, metric_diff = build_run_diff(
        current_manifest, previous_manifest, current_summary, previous_summary
    )

    assert set(cfg_diff["Parameter"]) == {"b", "c"}
    b_row = cfg_diff[cfg_diff["Parameter"] == "b"].iloc[0]
    assert b_row["Current"] == 2
    assert b_row["Previous"] == 1
    assert b_row["Delta"] == pytest.approx(1.0)
    c_row = cfg_diff[cfg_diff["Parameter"] == "c"].iloc[0]
    assert c_row["Delta"] == ""

    assert set(metric_diff["Metric"]) == {"terminal_AnnReturn", "monthly_AnnVol"}
    ann_return = metric_diff[metric_diff["Metric"] == "terminal_AnnReturn"].iloc[0]
    assert ann_return["Delta"] == pytest.approx(0.01)


def test_build_run_diff_handles_empty_summaries() -> None:
    empty = pd.DataFrame()
    cfg_diff, metric_diff = build_run_diff(None, None, empty, empty)

    assert cfg_diff.empty
    assert metric_diff.empty


def test_build_run_diff_aligns_by_agent() -> None:
    current_summary = pd.DataFrame(
        {
            "Agent": ["Base", "Alt"],
            "terminal_AnnReturn": [0.05, 0.03],
            "monthly_AnnVol": [0.1, 0.2],
        }
    )
    previous_summary = pd.DataFrame(
        {
            "Agent": ["Base", "Alt"],
            "terminal_AnnReturn": [0.04, 0.02],
            "monthly_AnnVol": [0.11, 0.19],
        }
    )

    _, metric_diff = build_run_diff({}, {}, current_summary, previous_summary)

    assert "Agent" in metric_diff.columns
    base_rows = metric_diff[metric_diff["Agent"] == "Base"]
    assert set(base_rows["Metric"]) >= {"terminal_AnnReturn", "monthly_AnnVol"}


def test_build_run_diff_aligns_by_combination_and_agent() -> None:
    current_summary = pd.DataFrame(
        {
            "Agent": ["Base", "Base"],
            "Combination": ["Run1", "Run2"],
            "terminal_AnnReturn": [0.05, 0.04],
            "monthly_AnnVol": [0.1, 0.12],
        }
    )
    previous_summary = pd.DataFrame(
        {
            "Agent": ["Base", "Base"],
            "Combination": ["Run1", "Run2"],
            "terminal_AnnReturn": [0.045, 0.035],
            "monthly_AnnVol": [0.11, 0.115],
        }
    )

    _, metric_diff = build_run_diff({}, {}, current_summary, previous_summary)

    assert {"Agent", "Combination"} <= set(metric_diff.columns)
    run1 = metric_diff[metric_diff["Combination"] == "Run1"]
    run2 = metric_diff[metric_diff["Combination"] == "Run2"]
    assert not run1.empty
    assert not run2.empty


def test_build_run_diff_handles_object_numeric_columns() -> None:
    current_summary = pd.DataFrame(
        {
            "Agent": ["Base", "Alt"],
            "terminal_AnnReturn": [0.05, 0.03],
            "monthly_TE": [None, 0.2],
        }
    )
    previous_summary = pd.DataFrame(
        {
            "Agent": ["Base", "Alt"],
            "terminal_AnnReturn": [0.04, 0.02],
            "monthly_TE": [None, 0.25],
        }
    )

    _, metric_diff = build_run_diff({}, {}, current_summary, previous_summary)

    te_rows = metric_diff[metric_diff["Metric"] == "monthly_TE"]
    assert not te_rows.empty
    alt_te = te_rows[te_rows["Agent"] == "Alt"].iloc[0]
    assert alt_te["Delta"] == pytest.approx(-0.05)


def test_build_run_diff_parses_percent_strings() -> None:
    current_summary = pd.DataFrame(
        {
            "Agent": ["Base"],
            "terminal_AnnReturn": ["5.0%"],
            "monthly_AnnVol": ["10%"],
        }
    )
    previous_summary = pd.DataFrame(
        {
            "Agent": ["Base"],
            "terminal_AnnReturn": ["4.0%"],
            "monthly_AnnVol": ["12%"],
        }
    )

    _, metric_diff = build_run_diff({}, {}, current_summary, previous_summary)

    ann_return = metric_diff[metric_diff["Metric"] == "terminal_AnnReturn"].iloc[0]
    ann_vol = metric_diff[metric_diff["Metric"] == "monthly_AnnVol"].iloc[0]
    assert ann_return["Delta"] == pytest.approx(0.01)
    assert ann_vol["Delta"] == pytest.approx(-0.02)


def test_build_run_diff_tolerant_parameter_float_repr() -> None:
    """Prior 0.3 vs current linspace-style 0.30000000000000004 must still align."""
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.3}, 0.011, -0.030),
        ]
    )
    current_theta = 0.1 + 0.2
    assert current_theta == 0.30000000000000004
    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": current_theta}, 0.012, -0.030),
        ]
    )
    manifest = {
        "seed": 42,
        "config": {"sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [0.3]}}}},
    }
    _, metric_diff = build_run_diff(manifest, manifest, current_df, prior_df)
    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert len(total_te) == 1
    assert total_te.iloc[0]["Delta"] == pytest.approx(0.001)


def test_build_run_diff_indexed_lookup_requires_all_parameter_axes() -> None:
    """Two-axis indexed lookup must require every declared parameter axis to match."""
    manifest = {
        "seed": 42,
        "config": {
            "sweep": {
                "method": "grid",
                "parameters": {
                    "theta_extpa": {"values": [0.5, 0.9]},
                    "active_share": {"values": [0.2, 0.8]},
                },
            }
        },
    }
    current_mismatch = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5, "active_share": 0.2}, 0.014, -0.032),
            ("Run1", {"theta_extpa": 0.9, "active_share": 0.8}, 0.016, -0.034),
        ]
    )
    prior_mismatch = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5, "active_share": 0.8}, 0.011, -0.030),
        ]
    )
    _, mismatch_diff = build_run_diff(manifest, manifest, current_mismatch, prior_mismatch)
    assert mismatch_diff.empty

    current_control = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5, "active_share": 0.2}, 0.014, -0.032),
        ]
    )
    prior_control = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5, "active_share": 0.8}, 0.099, -0.050),
            ("Run1", {"theta_extpa": 0.5, "active_share": 0.2}, 0.011, -0.030),
        ]
    )
    _, control_diff = build_run_diff(manifest, manifest, current_control, prior_control)
    total_te = control_diff[
        (control_diff["Metric"] == "monthly_TE") & (control_diff["Agent"] == "Total")
    ]
    assert len(total_te) == 1
    assert total_te.iloc[0]["Delta"] == pytest.approx(0.003)


def test_build_run_diff_reversed_real_sweep_grid_zero_te_delta_for_total() -> None:
    current_summary, prior_summary, current_manifest, prior_manifest = (
        _seed42_reversed_theta_extpa_summaries()
    )
    _, metric_diff = build_run_diff(
        current_manifest,
        prior_manifest,
        current_summary,
        prior_summary,
    )
    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert len(total_te) == 2
    assert (total_te["Delta"].abs() < 1e-9).all()


def test_build_run_diff_matched_point_nonzero_delta_when_metrics_change() -> None:
    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.0}, 0.010, -0.030),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.0}, 0.011, -0.030),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    _, metric_diff = build_run_diff(
        {"seed": 42},
        {"seed": 42},
        current_df,
        prior_df,
    )
    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert len(total_te) == 2
    run0 = total_te[total_te["Combination"] == "Run0"].iloc[0]
    run1 = total_te[total_te["Combination"] == "Run1"].iloc[0]
    assert run0["Delta"] == pytest.approx(-0.001)
    assert run1["Delta"] == pytest.approx(0.0)


def test_build_run_diff_missing_parameter_point_skips_spurious_te_delta() -> None:
    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5}, 0.012, -0.032),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.0}, 0.010, -0.030),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    _, metric_diff = build_run_diff({"seed": 42}, {"seed": 42}, current_df, prior_df)
    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert set(total_te["Combination"]) == {"Run1"}
    assert total_te.iloc[0]["Delta"] == pytest.approx(0.0)


def test_build_run_diff_duplicate_prior_parameter_point_skips_spurious_te_delta() -> None:
    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5}, 0.012, -0.032),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5}, 0.012, -0.032),
            ("Run2", {"theta_extpa": 0.5}, 0.013, -0.033),
        ]
    )
    _, metric_diff = build_run_diff({"seed": 42}, {"seed": 42}, current_df, prior_df)
    assert metric_diff.empty


def test_build_run_diff_sweep_vs_single_run_skips_spurious_te_delta() -> None:
    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.5}, 0.012, -0.032),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    prior_df = pd.DataFrame(
        [
            {"Agent": "Base", "monthly_TE": 0.0, "monthly_CVaR": -0.02},
            {"Agent": "Total", "monthly_TE": 0.099, "monthly_CVaR": -0.04},
        ]
    )
    _, metric_diff = build_run_diff({"seed": 42}, {"seed": 42}, current_df, prior_df)
    assert metric_diff.empty


def test_build_run_diff_mismatched_parameter_axes_skips_spurious_te_delta() -> None:
    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.0}, 0.010, -0.030),
            ("Run1", {"theta_extpa": 1.0}, 0.015, -0.035),
        ]
    )
    prior_rows: list[dict[str, object]] = []
    for combo, share, te in (("Run0", 0.2, 0.011), ("Run1", 0.8, 0.016)):
        prior_rows.extend(
            [
                {
                    "Agent": "Base",
                    "Combination": combo,
                    "active_share": share,
                    "monthly_TE": 0.0,
                },
                {
                    "Agent": "Total",
                    "Combination": combo,
                    "active_share": share,
                    "monthly_TE": te,
                },
            ]
        )
    prior_df = pd.DataFrame(prior_rows)
    _, metric_diff = build_run_diff({"seed": 42}, {"seed": 42}, current_df, prior_df)
    assert metric_diff.empty


def test_build_run_diff_bool_and_int_parameter_points_match_distinctly() -> None:
    """``True`` and ``1`` must not collapse into one prior-index bucket for the same agent."""
    manifest = {
        "seed": 42,
        "config": {
            "sweep": {
                "method": "grid",
                "parameters": {"use_hedge": {"values": [True, False, 0, 1]}},
            }
        },
    }
    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"use_hedge": True}, 0.010, -0.030),
            ("Run1", {"use_hedge": 1}, 0.011, -0.031),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"use_hedge": True}, 0.009, -0.029),
            ("Run1", {"use_hedge": 1}, 0.008, -0.028),
        ]
    )
    _, metric_diff = build_run_diff(manifest, manifest, current_df, prior_df)
    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert set(total_te["Combination"]) == {"Run0", "Run1"}
    run0 = total_te[total_te["Combination"] == "Run0"].iloc[0]
    run1 = total_te[total_te["Combination"] == "Run1"].iloc[0]
    assert run0["Delta"] == pytest.approx(0.001)
    assert run1["Delta"] == pytest.approx(0.003)


def test_build_run_diff_multi_row_without_id_columns_returns_empty_metrics() -> None:
    current_summary = pd.DataFrame(
        {
            "terminal_AnnReturn": [0.05, 0.04],
            "monthly_AnnVol": [0.1, 0.12],
        }
    )
    previous_summary = pd.DataFrame(
        {
            "terminal_AnnReturn": [0.045, 0.035],
            "monthly_AnnVol": [0.11, 0.115],
        }
    )

    _, metric_diff = build_run_diff({}, {}, current_summary, previous_summary)

    assert metric_diff.empty


def test_build_run_diff_declared_sweep_without_axes_blocks_combination_fallback() -> None:
    current_summary = pd.DataFrame(
        {
            "Agent": ["Base", "Base"],
            "Combination": ["Run1", "Run2"],
            "terminal_AnnReturn": [0.05, 0.04],
            "monthly_TE": [0.0, 0.0],
        }
    )
    previous_summary = pd.DataFrame(
        {
            "Agent": ["Base", "Base"],
            "Combination": ["Run1", "Run2"],
            "terminal_AnnReturn": [0.045, 0.035],
            "monthly_TE": [0.0, 0.0],
        }
    )
    manifest = {
        "config": {
            "sweep": {
                "method": "grid",
                "parameters": {"missing_param": {"values": [1]}},
            }
        }
    }

    _, metric_diff = build_run_diff(manifest, manifest, current_summary, previous_summary)

    assert metric_diff.empty


def test_build_run_diff_handles_numeric_string_config() -> None:
    current_manifest = {"config": {"alpha": "5", "beta": "10%"}}
    previous_manifest = {"config": {"alpha": "2", "beta": "8%"}}
    summary = pd.DataFrame({"terminal_AnnReturn": [0.05]})

    cfg_diff, _ = build_run_diff(current_manifest, previous_manifest, summary, summary)

    alpha_row = cfg_diff[cfg_diff["Parameter"] == "alpha"].iloc[0]
    beta_row = cfg_diff[cfg_diff["Parameter"] == "beta"].iloc[0]
    assert alpha_row["Delta"] == pytest.approx(3.0)
    assert beta_row["Delta"] == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("prior_theta", "expect_match"),
    [(1.9999999999, False), (0.02, True)],
    ids=["different-effective-shares", "equivalent-effective-shares"],
)
def test_build_run_diff_matches_normalized_share_parameters(
    prior_theta: float, expect_match: bool
) -> None:
    current_df = _parameterized_sweep_summary([("Run0", {"theta_extpa": 2.0}, 0.01103, -0.030)])
    prior_df = _parameterized_sweep_summary(
        [("Run0", {"theta_extpa": prior_theta}, 0.01922, -0.035)]
    )
    current_manifest = {
        "seed": 42,
        "config": {"sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [2.0]}}}},
    }
    prior_manifest = {
        "seed": 42,
        "config": {
            "sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [prior_theta]}}}
        },
    }

    _, metric_diff = build_run_diff(current_manifest, prior_manifest, current_df, prior_df)

    if expect_match:
        total_te = metric_diff[
            (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
        ]
        assert len(total_te) == 1
        assert total_te.iloc[0]["Delta"] == pytest.approx(0.01103 - 0.01922)
    else:
        assert metric_diff.empty


def test_build_run_diff_uses_cli_mode_override_for_sweep_axes() -> None:
    current_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.25, "active_share": 0.5}, 0.012, -0.032),
        ]
    )
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 0.0, "active_share": 0.25}, 0.008, -0.025),
            ("Run1", {"theta_extpa": 0.25, "active_share": 0.5}, 0.010, -0.030),
        ]
    )
    manifest = {
        "seed": 42,
        "config": {"analysis_mode": "returns"},
        "cli_args": {"mode": "alpha_shares"},
    }

    _, metric_diff = build_run_diff(manifest, manifest, current_df, prior_df)

    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert len(total_te) == 1
    assert total_te.iloc[0]["Delta"] == pytest.approx(0.002)


@pytest.mark.parametrize(
    ("current_theta", "first_prior_theta", "expected_prior"),
    [
        pytest.param(2.0, 0.02, "Run1", id="unique-exact-point"),
        pytest.param(2.0, 2.0, None, id="duplicate-exact-point"),
        pytest.param(2.0000000001, 0.02, None, id="normalized-tie"),
    ],
)
def test_build_run_diff_resolves_equivalent_normalized_share_points(
    current_theta: float, first_prior_theta: float, expected_prior: str | None
) -> None:
    from pa_core.reporting.sweep_parameter_match import (
        find_unique_prior_row,
        prior_rows_share_parameter_point,
    )

    params = {"theta_extpa": current_theta}
    current_df = _parameterized_sweep_summary([("Run0", params, 0.011, -0.030)])
    prior_df = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": first_prior_theta}, 0.010, -0.029),
            ("Run1", {"theta_extpa": 2.0}, 0.012, -0.031),
        ]
    )
    manifest = {
        "seed": 42,
        "config": {"sweep": {"parameters": {"theta_extpa": {"values": [0.02, 2.0]}}}},
    }

    _, metric_diff = build_run_diff(manifest, manifest, current_df, prior_df)

    cols = ("theta_extpa",)
    prior_totals = prior_df[prior_df["Agent"] == "Total"]
    assert prior_rows_share_parameter_point(prior_totals, cols, params) is (expected_prior is None)
    row = find_unique_prior_row(prior_df, param_cols=cols, params=params, agent="Total")
    if expected_prior is None:
        assert row is None
        assert metric_diff.empty
    else:
        assert row is not None
        assert row["Combination"] == expected_prior
        total_te = metric_diff[
            (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
        ]
        assert len(total_te) == 1
        assert total_te.iloc[0]["Delta"] == pytest.approx(0.011 - 0.012)


def test_build_run_diff_matches_each_raw_share_point_in_self_comparison() -> None:
    summary = _parameterized_sweep_summary(
        [
            ("Run0", {"theta_extpa": 1.0}, 0.011, -0.030),
            ("Run1", {"theta_extpa": 100.0}, 0.012, -0.031),
        ]
    )
    manifest = {
        "seed": 42,
        "config": {"sweep": {"parameters": {"theta_extpa": {"values": [1.0, 100.0]}}}},
    }

    _, metric_diff = build_run_diff(manifest, manifest, summary, summary)

    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert total_te["Previous"].tolist() == pytest.approx([0.011, 0.012])
    assert total_te["Delta"].tolist() == pytest.approx([0.0, 0.0])


def test_build_run_diff_allows_single_run_sensitivity_when_config_has_sweep() -> None:
    current_df = pd.DataFrame([{"Agent": "Total", "monthly_TE": 0.015, "monthly_CVaR": -0.03}])
    prior_df = pd.DataFrame([{"Agent": "Total", "monthly_TE": 0.012, "monthly_CVaR": -0.028}])
    manifest = {
        "seed": 42,
        "config": {
            "analysis_mode": "returns",
            "sweep": {"method": "grid", "parameters": {"theta_extpa": {"values": [0.25, 0.5]}}},
        },
        "cli_args": {"mode": "alpha_shares", "sensitivity": True},
    }

    _, metric_diff = build_run_diff(manifest, manifest, current_df, prior_df)

    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert len(total_te) == 1
    assert total_te.iloc[0]["Delta"] == pytest.approx(0.003)


def test_build_run_diff_allows_cli_single_with_sensitivity_mode_when_config_has_sweep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import yaml

    from pa_core.cli import main

    repo_root = Path(__file__).resolve().parents[1]
    index_path = repo_root / "data" / "sp500tr_fred_divyield.csv"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 10,
                "N_MONTHS": 12,
                "financing_mode": "broadcast",
                "analysis_mode": "single_with_sensitivity",
                "sweep": {
                    "method": "grid",
                    "parameters": {"theta_extpa": {"values": [0.25, 0.5]}},
                },
            }
        )
    )
    out_path = tmp_path / "single.xlsx"
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_a, **_k: None)
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(index_path),
            "--output",
            str(out_path),
            "--seed",
            "42",
        ],
        emit_deprecation_warning=False,
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text())
    summary = pd.read_excel(out_path, sheet_name="Summary")
    assert "Combination" not in summary.columns
    assert manifest["cli_args"]["mode"] is None
    assert manifest["cli_args"]["sensitivity"] is False

    _, metric_diff = build_run_diff(manifest, manifest, summary, summary)

    total_te = metric_diff[
        (metric_diff["Metric"] == "monthly_TE") & (metric_diff["Agent"] == "Total")
    ]
    assert len(total_te) == 1
    assert total_te.iloc[0]["Delta"] == pytest.approx(0.0)
