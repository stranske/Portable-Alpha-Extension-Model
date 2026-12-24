"""Test sensitivity analysis functionality in CLI."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pa_core.cli import main


def test_sensitivity_flag_added():
    """Test that --sensitivity flag is accepted by argument parser."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config_file = Path(temp_dir) / "config.yml"
        index_file = Path(temp_dir) / "index.csv"
        output_file = Path(temp_dir) / "output.xlsx"

        # Create minimal config file (use working config from example)
        config_file.write_text("""
N_SIMULATIONS: 100
N_MONTHS: 12
financing_mode: broadcast
analysis_mode: returns
external_pa_capital: 100.0
active_ext_capital: 50.0
internal_pa_capital: 150.0
total_fund_capital: 300.0
w_beta_H: 0.5
w_alpha_H: 0.5
theta_extpa: 0.5
active_share: 0.5
mu_H: 0.04
sigma_H: 0.01
mu_E: 0.05
sigma_E: 0.02
mu_M: 0.03
sigma_M: 0.01
""")

        # Create minimal index file
        index_data = pd.DataFrame(
            {
                "Date": pd.date_range("2020-01-01", periods=10, freq="ME"),
                "Monthly_TR": [
                    0.01,
                    -0.02,
                    0.03,
                    0.01,
                    -0.01,
                    0.02,
                    0.01,
                    0.00,
                    0.02,
                    0.01,
                ],
            }
        )
        index_data.to_csv(index_file, index=False)

        # Mock the expensive parts of the simulation
        with (
            patch("pa_core.sim.draw_joint_returns") as mock_draws,
            patch("pa_core.sim.draw_financing_series") as mock_financing,
            patch("pa_core.simulations.simulate_agents") as mock_simulate,
            patch("pa_core.sim.metrics.summary_table") as mock_summary,
            patch("pa_core.reporting.export_to_excel"),
            patch("pa_core.agents.registry.build_from_config") as mock_build_agents,
            patch("pa_core.sim.covariance.build_cov_matrix") as mock_build_cov,
        ):
            # Mock the simulation properly
            mock_draws.return_value = ([], [], [], [])  # r_beta, r_H, r_E, r_M
            mock_financing.return_value = ([], [], [])  # f_int, f_ext, f_act
            mock_build_agents.return_value = []
            mock_simulate.return_value = {"Base": [[0.01, 0.02, 0.01]]}
            mock_summary.return_value = pd.DataFrame(
                {"Agent": ["Base"], "terminal_AnnReturn": [8.5], "monthly_AnnVol": [12.0]}
            )
            mock_build_cov.return_value = np.eye(4)

            # Test that --sensitivity flag doesn't cause parser error
            try:
                main(
                    [
                        "--config",
                        str(config_file),
                        "--index",
                        str(index_file),
                        "--output",
                        str(output_file),
                        "--sensitivity",
                    ]
                )
            except SystemExit:
                # CLI should parse arguments without SystemExit due to unknown flag
                pytest.fail("--sensitivity flag was not recognized by argument parser")


def test_sensitivity_analysis_execution():
    """Test that sensitivity analysis actually runs when --sensitivity is provided."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config_file = Path(temp_dir) / "config.yml"
        index_file = Path(temp_dir) / "index.csv"
        output_file = Path(temp_dir) / "output.xlsx"

        # Create minimal config file (use working config from example)
        config_file.write_text("""
N_SIMULATIONS: 100
N_MONTHS: 12
financing_mode: broadcast
analysis_mode: returns
external_pa_capital: 100.0
active_ext_capital: 50.0
internal_pa_capital: 150.0
total_fund_capital: 300.0
w_beta_H: 0.5
w_alpha_H: 0.5
theta_extpa: 0.5
active_share: 0.5
mu_H: 0.04
sigma_H: 0.01
mu_E: 0.05
sigma_E: 0.02
mu_M: 0.03
sigma_M: 0.01
""")

        # Create minimal index file
        index_data = pd.DataFrame(
            {
                "Date": pd.date_range("2020-01-01", periods=10, freq="ME"),
                "Monthly_TR": [
                    0.01,
                    -0.02,
                    0.03,
                    0.01,
                    -0.01,
                    0.02,
                    0.01,
                    0.00,
                    0.02,
                    0.01,
                ],
            }
        )
        index_data.to_csv(index_file, index=False)

        with (
            patch("pa_core.sim.draw_joint_returns") as mock_draws,
            patch("pa_core.simulations.simulate_agents") as mock_simulate,
            patch("pa_core.sim.metrics.summary_table") as mock_summary,
            patch("pa_core.reporting.export_to_excel"),
            patch("pa_core.agents.registry.build_from_config") as mock_build_agents,
            patch("pa_core.sim.covariance.build_cov_matrix") as mock_build_cov,
            patch("builtins.print") as mock_print,
        ):
            # Mock simulation results
            mock_summary.return_value = pd.DataFrame(
                {"Agent": ["Base"], "terminal_AnnReturn": [8.5], "monthly_AnnVol": [12.0]}
            )

            mock_build_agents.return_value = []
            mock_simulate.return_value = {"Base": [[0.01, 0.02, 0.01]]}
            mock_draws.return_value = ([], [], [], [])
            mock_build_cov.return_value = np.eye(4)

            main(
                [
                    "--config",
                    str(config_file),
                    "--index",
                    str(index_file),
                    "--output",
                    str(output_file),
                    "--sensitivity",
                ]
            )

            # Check that sensitivity analysis messages were printed
            print_calls = [str(call) for call in mock_print.call_args_list]
            sensitivity_messages = [
                call for call in print_calls if "sensitivity" in call.lower() or "🔍" in call
            ]

            assert (
                len(sensitivity_messages) > 0
            ), "Sensitivity analysis messages not found in output"


def test_sensitivity_sets_tornado_deltas(monkeypatch, tmp_path):
    config_file = tmp_path / "config.yml"
    index_file = tmp_path / "index.csv"
    output_file = tmp_path / "output.xlsx"

    config_file.write_text("""
N_SIMULATIONS: 100
N_MONTHS: 12
financing_mode: broadcast
analysis_mode: returns
external_pa_capital: 100.0
active_ext_capital: 50.0
internal_pa_capital: 150.0
total_fund_capital: 300.0
w_beta_H: 0.5
w_alpha_H: 0.5
theta_extpa: 0.5
active_share: 0.5
mu_H: 0.04
sigma_H: 0.01
mu_E: 0.05
sigma_E: 0.02
mu_M: 0.03
sigma_M: 0.01
""")

    index_data = pd.DataFrame(
        {
            "Date": pd.date_range("2020-01-01", periods=10, freq="ME"),
            "Monthly_TR": [
                0.01,
                -0.02,
                0.03,
                0.01,
                -0.01,
                0.02,
                0.01,
                0.00,
                0.02,
                0.01,
            ],
        }
    )
    index_data.to_csv(index_file, index=False)

    captured: dict[str, object] = {}

    def _stub_export_to_excel(inputs_dict, *_args, **_kwargs):
        captured["inputs_dict"] = inputs_dict

    monkeypatch.setattr("pa_core.reporting.export_to_excel", _stub_export_to_excel)
    monkeypatch.setattr("pa_core.agents.registry.build_from_config", lambda _cfg: object())
    monkeypatch.setattr(
        "pa_core.sim.draw_financing_series",
        lambda *_args, **_kwargs: (
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
        ),
    )
    monkeypatch.setattr(
        "pa_core.sim.draw_joint_returns",
        lambda *_args, **_kwargs: (
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
        ),
    )
    monkeypatch.setattr(
        "pa_core.sim.covariance.build_cov_matrix",
        lambda *_args, **_kwargs: np.zeros((4, 4)),
    )
    monkeypatch.setattr(
        "pa_core.simulations.simulate_agents",
        lambda *_args, **_kwargs: {"Base": np.array([[0.01, 0.02]])},
    )
    monkeypatch.setattr(
        "pa_core.sim.metrics.summary_table",
        lambda *_args, **_kwargs: pd.DataFrame(
            {"Agent": ["Base"], "terminal_AnnReturn": [0.05], "monthly_AnnVol": [0.1]}
        ),
    )

    main(
        [
            "--config",
            str(config_file),
            "--index",
            str(index_file),
            "--output",
            str(output_file),
            "--sensitivity",
        ]
    )

    inputs_dict = captured.get("inputs_dict")
    assert isinstance(inputs_dict, dict)
    sens_df = inputs_dict.get("_sensitivity_df")
    assert isinstance(sens_df, pd.DataFrame)
    assert {
        "Parameter",
        "Base",
        "Minus",
        "Plus",
        "Low",
        "High",
        "DeltaAbs",
    }.issubset(sens_df.columns)
    # Summary has no Total row here, so the evaluator falls back to Base.
    assert sens_df.attrs.get("agent") == "Base"


def test_sensitivity_analysis_error_logging():
    """Test that parameter evaluation failures are properly logged."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config_file = Path(temp_dir) / "config.yml"
        index_file = Path(temp_dir) / "index.csv"
        output_file = Path(temp_dir) / "output.xlsx"

        # Create config that might cause evaluation errors
        config_file.write_text("""
N_SIMULATIONS: 100
N_MONTHS: 12
financing_mode: broadcast
analysis_mode: returns
external_pa_capital: 100.0
active_ext_capital: 50.0
internal_pa_capital: 150.0
total_fund_capital: 300.0
w_beta_H: 0.5
w_alpha_H: 0.5
theta_extpa: 0.5
active_share: 0.5
mu_H: 0.04
sigma_H: 0.01
mu_E: 0.05
sigma_E: 0.02
mu_M: 0.03
sigma_M: 0.01
""")

        # Create minimal index file
        index_data = pd.DataFrame(
            {
                "Date": pd.date_range("2020-01-01", periods=10, freq="ME"),
                "Monthly_TR": [
                    0.01,
                    -0.02,
                    0.03,
                    0.01,
                    -0.01,
                    0.02,
                    0.01,
                    0.00,
                    0.02,
                    0.01,
                ],
            }
        )
        index_data.to_csv(index_file, index=False)

        with (
            patch("pa_core.sim.metrics.summary_table") as mock_summary,
            patch("pa_core.reporting.export_to_excel"),
            patch("pa_core.agents.registry.build_from_config") as mock_build_agents,
            patch("pa_core.sim.draw_joint_returns") as mock_draws,
            patch("pa_core.sim.draw_financing_series") as mock_financing,
            patch("pa_core.simulations.simulate_agents") as mock_simulate,
            patch("pa_core.sim.covariance.build_cov_matrix") as mock_build_cov,
            patch("builtins.print") as mock_print,
        ):
            # Mock main simulation to return valid results
            mock_summary.return_value = pd.DataFrame(
                {"Agent": ["Base"], "terminal_AnnReturn": [8.5], "monthly_AnnVol": [12.0]}
            )

            # Mock one of the evaluation steps to raise an exception
            call_count = 0

            def side_effect_simulate(*args, **kwargs):
                nonlocal call_count
                # Raise exception on second and subsequent calls (sensitivity analysis calls)
                if call_count > 1:
                    raise ValueError("Simulated parameter evaluation failure")
                call_count += 1
                return {"Base": [[0.01, 0.02, 0.01]]}

            mock_simulate.side_effect = side_effect_simulate
            mock_build_agents.return_value = []
            mock_draws.return_value = ([], [], [], [])
            mock_financing.return_value = ([], [], [])
            mock_build_cov.return_value = np.eye(4)

            main(
                [
                    "--config",
                    str(config_file),
                    "--index",
                    str(index_file),
                    "--output",
                    str(output_file),
                    "--sensitivity",
                ]
            )

            # Check that failure messages were printed
            print_calls = [str(call) for call in mock_print.call_args_list]
            error_messages = [
                call for call in print_calls if "failed" in call.lower() or "⚠️" in call
            ]

            assert (
                len(error_messages) > 0
            ), "Parameter evaluation failure messages not found in output"


_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXAMPLE_CONFIG = _REPO_ROOT / "examples" / "scenarios" / "my_first_scenario.yml"
_EXAMPLE_INDEX = _REPO_ROOT / "data" / "sp500tr_fred_divyield.csv"


def _run_sensitivity(config_path: Path, output_path: Path, monkeypatch) -> dict[str, object]:
    captured: dict[str, object] = {}

    def _stub_export_to_excel(inputs_dict, *_args, **_kwargs):
        captured["inputs_dict"] = inputs_dict

    monkeypatch.setattr("pa_core.reporting.export_to_excel", _stub_export_to_excel)
    main(
        [
            "--config",
            str(config_path),
            "--index",
            str(_EXAMPLE_INDEX),
            "--output",
            str(output_path),
            "--seed",
            "1",
            "--sensitivity",
        ]
    )
    inputs_dict = captured.get("inputs_dict")
    assert isinstance(inputs_dict, dict)
    return inputs_dict


def test_sensitivity_mu_E_moves_total_return(monkeypatch, tmp_path, capsys):
    """mu_E bumps must move the Total portfolio return, not the Base benchmark."""
    from pa_core.reporting import export_packet

    example_cfg = tmp_path / "example.yml"
    example_cfg.write_text(
        _EXAMPLE_CONFIG.read_text().replace("N_SIMULATIONS: 1000", "N_SIMULATIONS: 200")
    )
    assert "N_SIMULATIONS: 200" in example_cfg.read_text()

    extension_cfg = tmp_path / "extension.yml"
    extension_cfg.write_text("""
N_SIMULATIONS: 200
N_MONTHS: 12
financing_mode: broadcast
analysis_mode: returns
external_pa_capital: 50.0
active_ext_capital: 150.0
internal_pa_capital: 100.0
total_fund_capital: 300.0
w_beta_H: 0.5
w_alpha_H: 0.5
theta_extpa: 0.5
active_share: 0.8
return_unit: annual
mu_H_annual: 0.04
sigma_H_annual: 0.01
mu_E_annual: 0.06
sigma_E_annual: 0.03
mu_M_annual: 0.03
sigma_M_annual: 0.02
""")

    for name, cfg_path in (("example", example_cfg), ("extension", extension_cfg)):
        inputs_dict = _run_sensitivity(cfg_path, tmp_path / f"{name}.xlsx", monkeypatch)
        stdout = capsys.readouterr().out

        sens_df = inputs_dict.get("_sensitivity_df")
        assert isinstance(sens_df, pd.DataFrame), name
        assert sens_df.attrs.get("agent") == "Total", name
        mu_e = sens_df.set_index("Parameter").loc["mu_E"]
        assert mu_e["DeltaAbs"] > 1e-6, f"{name}: mu_E delta on Total is zero"
        assert mu_e["Plus"] > mu_e["Base"] > mu_e["Minus"], name

        # Stdout reports fractional deltas as percentage points (x100).
        plus_delta_pp = (mu_e["Plus"] - mu_e["Base"]) * 100
        assert "Total terminal_AnnReturn, percentage points" in stdout, name
        assert f"mu_E_+5%{'':12} | Delta: {plus_delta_pp:+8.4f} pp" in stdout, name

        # Every packet tornado renders from the same corrected table.
        figs = export_packet._packet_render_figures(
            figs=[], summary_df=pd.DataFrame(), inputs_dict=inputs_dict
        )
        tornado_figs = [f for f in figs if f.layout.title.text == "Sensitivity Tornado"]
        assert tornado_figs, name
        for fig in tornado_figs:
            bars = dict(zip(fig.data[0].y, fig.data[0].x))
            assert bars["mu_E"] == pytest.approx(mu_e["DeltaAbs"]), name
            assert "Total terminal_AnnReturn" in fig.layout.xaxis.title.text, name


def test_sensitivity_agent_falls_back_when_missing():
    from pa_core.cli import _resolve_sensitivity_agent

    summary = pd.DataFrame({"Agent": ["Base", "Total", "ExternalPA"]})
    assert _resolve_sensitivity_agent(summary, "Total") == "Total"
    assert _resolve_sensitivity_agent(summary, "ExternalPA") == "ExternalPA"
    assert _resolve_sensitivity_agent(summary, "Missing") == "Total"
    assert _resolve_sensitivity_agent(summary[summary["Agent"] != "Total"], "Total") == "Base"
    assert _resolve_sensitivity_agent(pd.DataFrame({"Agent": ["Other"]}), "Total") is None
    assert _resolve_sensitivity_agent(pd.DataFrame({"x": [1]}), "Total") is None
