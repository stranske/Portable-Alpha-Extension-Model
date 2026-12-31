"""Tests for export packet functionality."""

import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from pa_core.reporting.export_packet import create_export_packet

# Module-level cached empty DataFrame to avoid repeated creation during tests
# This provides better performance and follows the same pattern used in pa_core/sweep.py
_EMPTY_DATAFRAME = pd.DataFrame()


def create_test_data():
    """Create test data for export packet tests."""
    summary_df = pd.DataFrame(
        {
            "terminal_AnnReturn": [0.05, 0.07, 0.06],
            "monthly_AnnVol": [0.12, 0.15, 0.13],
            "terminal_ShortfallProb": [0.1, 0.15, 0.12],
            "monthly_VaR": [0.08, 0.12, 0.10],
        }
    )

    raw_returns_dict = {"Summary": summary_df}

    inputs_dict = {"N_SIMULATIONS": 1000, "N_MONTHS": 12, "analysis_mode": "returns"}

    # Create a simple test figure
    fig = go.Figure()
    fig.add_scatter(
        x=summary_df["monthly_AnnVol"],
        y=summary_df["terminal_AnnReturn"],
        mode="markers",
        name="Risk-Return",
    )
    fig.update_layout(title="Risk-Return Analysis", xaxis_title="Volatility", yaxis_title="Return")

    return summary_df, raw_returns_dict, inputs_dict, fig


def test_export_packet_creates_files():
    """Test that export packet creates both PPTX and Excel files."""
    summary_df, raw_returns_dict, inputs_dict, fig = create_test_data()

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            pptx_path, excel_path = create_export_packet(
                figs=[fig],
                summary_df=summary_df,
                raw_returns_dict=raw_returns_dict,
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_packet"),
            )

            # Check that files were created
            assert Path(pptx_path).exists(), f"PPTX file not created: {pptx_path}"
            assert Path(excel_path).exists(), f"Excel file not created: {excel_path}"

            # Check file sizes (should be reasonable)
            pptx_size = Path(pptx_path).stat().st_size
            excel_size = Path(excel_path).stat().st_size

            assert pptx_size > 1000, f"PPTX file too small: {pptx_size} bytes"
            assert excel_size > 1000, f"Excel file too small: {excel_size} bytes"

        except RuntimeError as e:
            if "Chrome" in str(e) or "Chromium" in str(e) or "Kaleido" in str(e):
                pytest.skip("Chrome/Chromium not available in test environment")
            else:
                raise


def test_export_packet_with_alt_text():
    """Test that export packet works with alt text."""
    summary_df, raw_returns_dict, inputs_dict, fig = create_test_data()

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            pptx_path, excel_path = create_export_packet(
                figs=[fig],
                summary_df=summary_df,
                raw_returns_dict=raw_returns_dict,
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_packet_alt"),
                alt_texts=["Risk-return scatter plot for investment analysis"],
            )

            # Files should still be created successfully
            assert Path(pptx_path).exists()
            assert Path(excel_path).exists()

        except RuntimeError as e:
            if "Chrome" in str(e) or "Chromium" in str(e) or "Kaleido" in str(e):
                pytest.skip("Chrome/Chromium not available in test environment")
            else:
                raise


def test_export_packet_handles_empty_data():
    """Test that export packet handles edge cases gracefully."""
    # Use module-level cached empty DataFrame instead of creating new instances
    # This follows the recommended pattern and avoids function attribute caching
    empty_summary = _EMPTY_DATAFRAME

    inputs_dict: dict[str, object] = {"test": "value"}
    raw_returns_dict = {"Empty": empty_summary}

    fig = go.Figure()
    fig.update_layout(title="Empty Chart")

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            pptx_path, excel_path = create_export_packet(
                figs=[fig],
                summary_df=empty_summary,
                raw_returns_dict=raw_returns_dict,
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_empty"),
            )

            # Should still create files even with empty data
            assert Path(pptx_path).exists()
            assert Path(excel_path).exists()

        except RuntimeError as e:
            if "Chrome" in str(e) or "Chromium" in str(e) or "Kaleido" in str(e):
                pytest.skip("Chrome/Chromium not available in test environment")
            else:
                raise


def test_export_packet_skips_run_diff_when_no_prior_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """First-run packets pass an empty prev summary; diff must stay disabled."""
    summary_df, raw_returns_dict, inputs_dict, fig = create_test_data()

    def _unexpected_build_run_diff(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("build_run_diff must not run without a prior manifest or summary")

    monkeypatch.setattr(
        "pa_core.reporting.run_diff.build_run_diff",
        _unexpected_build_run_diff,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            pptx_path, excel_path = create_export_packet(
                figs=[fig],
                summary_df=summary_df,
                raw_returns_dict=raw_returns_dict,
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_packet_first_run"),
                prev_summary_df=pd.DataFrame(),
                prev_manifest=None,
            )
            assert Path(pptx_path).exists()
            assert Path(excel_path).exists()
            with pd.ExcelFile(excel_path) as workbook:
                assert "ConfigDiff" not in workbook.sheet_names
                assert "MetricDiff" not in workbook.sheet_names
        except RuntimeError as e:
            if "Chrome" in str(e) or "Chromium" in str(e) or "Kaleido" in str(e):
                pytest.skip("Chrome/Chromium not available in test environment")
            raise


def test_export_packet_honors_should_build_run_diff_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Packet export must consult should_build_run_diff before calling build_run_diff."""
    summary_df, raw_returns_dict, inputs_dict, fig = create_test_data()
    prev_summary = summary_df.copy()
    prev_manifest = {"seed": 9, "config": {"N_SIMULATIONS": 500}}

    gate_calls: list[tuple[object, object]] = []

    def _record_gate(previous_manifest: object, previous_summary: object) -> bool:
        gate_calls.append((previous_manifest, previous_summary))
        return False

    def _unexpected_build_run_diff(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("build_run_diff must not run when should_build_run_diff is false")

    monkeypatch.setattr(
        "pa_core.reporting.run_diff.should_build_run_diff",
        _record_gate,
    )
    monkeypatch.setattr(
        "pa_core.reporting.run_diff.build_run_diff",
        _unexpected_build_run_diff,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            pptx_path, excel_path = create_export_packet(
                figs=[fig],
                summary_df=summary_df,
                raw_returns_dict=raw_returns_dict,
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_packet_gated_diff"),
                manifest={"seed": 1},
                prev_summary_df=prev_summary,
                prev_manifest=prev_manifest,
            )
            assert gate_calls == [(prev_manifest, prev_summary)]
            assert Path(pptx_path).exists()
            assert Path(excel_path).exists()
        except RuntimeError as e:
            if "Chrome" in str(e) or "Chromium" in str(e) or "Kaleido" in str(e):
                pytest.skip("Chrome/Chromium not available in test environment")
            raise


def test_export_packet_diff_appendix():
    summary_df, raw_returns_dict, inputs_dict, fig = create_test_data()
    summary_df = summary_df.copy()
    summary_df.insert(0, "Agent", [f"Row{i}" for i in range(len(summary_df))])

    prev_summary = summary_df.copy()
    prev_summary["terminal_AnnReturn"] = prev_summary["terminal_AnnReturn"] + 0.01
    prev_manifest = {"config": {"N_SIMULATIONS": 500}}
    curr_manifest = {"config": {"N_SIMULATIONS": 1000}}

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            pptx_path, excel_path = create_export_packet(
                figs=[fig],
                summary_df=summary_df,
                raw_returns_dict=raw_returns_dict,
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_packet_diff"),
                manifest=curr_manifest,
                prev_summary_df=prev_summary,
                prev_manifest=prev_manifest,
            )

            assert Path(pptx_path).exists()
            assert Path(excel_path).exists()

            cfg_diff = pd.read_excel(excel_path, sheet_name="ConfigDiff")
            met_diff = pd.read_excel(excel_path, sheet_name="MetricDiff")
            assert "Parameter" in cfg_diff.columns
            assert "Metric" in met_diff.columns

            from pptx import Presentation

            prs = Presentation(pptx_path)
            texts = [
                shape.text
                for slide in prs.slides
                for shape in slide.shapes
                if getattr(shape, "has_text_frame", False) and getattr(shape.text_frame, "text", "")
            ]
            assert any("Config Changes" in t for t in texts)
            assert any("Metric Changes" in t for t in texts)

            from tests.test_reporting_run_diff import _seed42_reversed_theta_extpa_summaries

            sweep_summary, reversed_summary, sweep_manifest, reversed_manifest = (
                _seed42_reversed_theta_extpa_summaries()
            )
            _, sweep_excel = create_export_packet(
                figs=[fig],
                summary_df=sweep_summary,
                raw_returns_dict={"Summary": sweep_summary},
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_packet_diff_reordered_sweep"),
                manifest=sweep_manifest,
                prev_summary_df=reversed_summary,
                prev_manifest=reversed_manifest,
            )
            sweep_metric_diff = pd.read_excel(sweep_excel, sheet_name="MetricDiff")
            total_te = sweep_metric_diff[
                (sweep_metric_diff["Metric"] == "monthly_TE")
                & (sweep_metric_diff["Agent"] == "Total")
            ]
            assert len(total_te) == 2
            assert (total_te["Delta"].abs() < 1e-9).all()
        except RuntimeError as e:
            if "Chrome" in str(e) or "Chromium" in str(e) or "Kaleido" in str(e):
                pytest.skip("Chrome/Chromium not available in test environment")
            else:
                raise


def test_export_packet_includes_stress_delta():
    summary_df, raw_returns_dict, inputs_dict, fig = create_test_data()
    stress_delta = pd.DataFrame(
        {"Agent": ["Total"], "terminal_AnnReturn": [-0.03], "monthly_AnnVol": [0.02]}
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            pptx_path, excel_path = create_export_packet(
                figs=[fig],
                summary_df=summary_df,
                raw_returns_dict=raw_returns_dict,
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_packet_stress"),
                stress_delta_df=stress_delta,
            )

            stress_sheet = pd.read_excel(excel_path, sheet_name="StressDelta")
            assert "Agent" in stress_sheet.columns

            from pptx import Presentation

            prs = Presentation(pptx_path)
            texts = [
                shape.text
                for slide in prs.slides
                for shape in slide.shapes
                if getattr(shape, "has_text_frame", False) and getattr(shape.text_frame, "text", "")
            ]
            assert any("Stress Delta" in t for t in texts)
        except RuntimeError as e:
            if "Chrome" in str(e) or "Chromium" in str(e) or "Kaleido" in str(e):
                pytest.skip("Chrome/Chromium not available in test environment")
            else:
                raise


def test_empty_dataframe_caching():
    """Test that the module-level cached empty DataFrame works as expected."""
    # The cached DataFrame should be the same object when accessed multiple times
    empty1 = _EMPTY_DATAFRAME
    empty2 = _EMPTY_DATAFRAME

    # Same object in memory (identity check)
    assert empty1 is empty2, "Cached DataFrame should be the same object"

    # Proper DataFrame properties
    assert isinstance(empty1, pd.DataFrame), "Should be a DataFrame"
    assert empty1.empty, "Should be empty"
    assert len(empty1) == 0, "Should have no rows"
    assert len(empty1.columns) == 0, "Should have no columns"


def test_no_function_attribute_caching_antipattern():
    """Test that we don't use the function attribute caching anti-pattern.

    This test verifies that we've eliminated the hard-to-maintain pattern:
    if not hasattr(function_name, '_cache'):
        function_name._cache = pd.DataFrame()
    """
    # The function should not have any cache attributes attached to it
    fn = test_export_packet_handles_empty_data
    assert not hasattr(fn, "_empty_summary_cache"), "must not attach cache attrs to function"
    assert not hasattr(fn, "_cache"), "must not attach generic cache attrs to function"

    # Instead, we should use the module-level pattern
    assert "_EMPTY_DATAFRAME" in globals(), "Should use module-level cached variable"
    assert isinstance(_EMPTY_DATAFRAME, pd.DataFrame), "Module-level cache should be a DataFrame"


def test_export_packet_manifest_details():
    summary_df, raw_returns_dict, inputs_dict, fig = create_test_data()
    manifest = {
        "git_commit": "abc123",
        "timestamp": "2025-01-01T00:00:00Z",
        "seed": 42,
        "data_files": {f"/tmp/data_{idx}.csv": f"{idx:064x}" for idx in range(9)},
        "cli_args": {"mode": "batch"},
        "config": {
            "N_SIMULATIONS": 500,
            "N_MONTHS": 24,
            "w_beta_H": 0.6,
            "w_alpha_H": 0.4,
        },
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            pptx_path, excel_path = create_export_packet(
                figs=[fig],
                summary_df=summary_df,
                raw_returns_dict=raw_returns_dict,
                inputs_dict=inputs_dict,
                base_filename=str(Path(tmpdir) / "test_packet_manifest"),
                manifest=manifest,
            )

            assert Path(pptx_path).exists()
            assert Path(excel_path).exists()

            from pptx import Presentation

            prs = Presentation(pptx_path)
            texts = [
                shape.text
                for slide in prs.slides
                for shape in slide.shapes
                if getattr(shape, "has_text_frame", False) and getattr(shape.text_frame, "text", "")
            ]

            joined = "\n".join(texts)
            assert "Reproducibility Manifest" in joined
            assert "Commit: abc123" in joined
            assert "Seed: 42" in joined
            assert "Data files (sha256):" in joined
            assert "and 1 more" in joined
            assert "Mode: batch" in joined
            assert "Key config fields:" in joined
            assert "N_SIMULATIONS" in joined
            assert "N_MONTHS" in joined
            assert "w_beta_H" in joined
            assert "w_alpha_H" in joined
        except RuntimeError as e:
            if "Chrome" in str(e) or "Chromium" in str(e) or "Kaleido" in str(e):
                pytest.skip("Chrome/Chromium not available in test environment")
            else:
                raise


if __name__ == "__main__":
    # Run tests directly if executed as script
    try:
        test_export_packet_creates_files()
        test_export_packet_with_alt_text()
        test_export_packet_handles_empty_data()
        print("✅ All tests passed!")
    except Exception as e:
        print(f"❌ Test failed: {e}")
        raise
