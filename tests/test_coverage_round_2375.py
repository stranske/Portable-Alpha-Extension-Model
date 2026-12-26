"""Regression coverage for the #2375 comparison and CLI error paths."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
import yaml

import pa_core
from pa_core.cli import main
from pa_core.llm.compare_runs import (
    _largest_metric_delta,
    build_metric_catalog,
    compare_runs,
    load_prior_manifest,
    load_prior_summary,
)
from pa_core.run_artifact_bundle import RunArtifactBundle
from pa_core.viz import export_backend as viz_export_backend
from pa_core.viz import utils as viz_utils


def test_compare_run_helpers_reject_unusable_artifacts(tmp_path: Path) -> None:
    """Unreadable or structurally invalid artifacts must not look usable."""
    non_mapping_path = tmp_path / "not-a-manifest.json"
    non_mapping_path.write_text(json.dumps(["not", "a", "mapping"]))

    assert load_prior_manifest(None) == (None, None)
    assert load_prior_manifest({"previous_run": str(non_mapping_path)}) == (
        None,
        non_mapping_path,
    )
    assert load_prior_summary(None) == (None, None)
    assert load_prior_summary({"cli_args": "not-a-mapping"}) == (None, None)


def test_compare_runs_explains_missing_prior_summary(tmp_path: Path) -> None:
    """A valid prior manifest without a workbook is a distinct user error."""
    prior_manifest_path = tmp_path / "prior-manifest.json"
    prior_manifest_path.write_text(json.dumps({"cli_args": {"output": "missing.xlsx"}}))

    with pytest.raises(ValueError, match="No readable prior summary found"):
        compare_runs(
            current_summary=pd.DataFrame({"monthly_TE": [0.01]}),
            current_manifest={"previous_run": str(prior_manifest_path)},
            questions="What changed?",
        )


def test_compare_runs_rejects_missing_prior_manifest() -> None:
    """A request without a previous manifest cannot produce a comparison."""
    with pytest.raises(ValueError, match="No readable prior manifest"):
        compare_runs(
            current_summary=pd.DataFrame({"monthly_TE": [0.01]}),
            current_manifest=None,
            questions="What changed?",
        )


def test_compare_runs_survives_fleet_event_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Telemetry failure must not discard an otherwise valid comparison."""
    prior_summary = pd.DataFrame({"monthly_TE": [0.01]})
    monkeypatch.setattr(
        "pa_core.llm.compare_runs.load_prior_manifest",
        lambda _manifest: ({"seed": 1, "cli_args": {"output": "prior.xlsx"}}, Path("prior.json")),
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs.load_prior_summary",
        lambda _manifest, *, manifest_path: (prior_summary, Path("prior.xlsx")),
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs._invoke_comparison_llm",
        lambda *_args, **_kwargs: "comparison complete",
    )
    monkeypatch.setattr(
        "pa_core.llm.compare_runs.record_fleet_event",
        lambda _event: (_ for _ in ()).throw(RuntimeError("telemetry unavailable")),
    )

    text, _, payload = compare_runs(
        current_summary=pd.DataFrame({"monthly_TE": [0.02]}),
        current_manifest={"seed": 2},
        questions="What changed?",
    )

    assert text == "comparison complete"
    assert payload.status == "success"


def test_metric_catalog_rejects_non_dataframe_and_empty_delta() -> None:
    """Comparison input validation cannot silently turn invalid inputs into metrics."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        build_metric_catalog("not-a-dataframe")

    assert _largest_metric_delta({"current": 0.1}, {"prior": 0.2}) is None


def _write_single_run_config(tmp_path: Path, *, n_months: int = 1) -> tuple[Path, Path, Path]:
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "N_SIMULATIONS": 1,
                "N_MONTHS": n_months,
                "financing_mode": "broadcast",
                "analysis_mode": "single_with_sensitivity",
            }
        )
    )
    index = Path(__file__).resolve().parents[1] / "data/sp500tr_fred_divyield.csv"
    return config, index, tmp_path / "result.xlsx"


def _single_run_argv(config: Path, index: Path, output: Path, *extra: str) -> list[str]:
    """`--sensitivity` keeps the CLI out of the parameter-sweep branch.

    Historically `--mode` defaulted to `returns` and replaced the config's `analysis_mode`; callers
    passed `--sensitivity` here to stay on the single-run route. Config mode now wins unless `--mode`
    is passed explicitly.
    """
    return [
        "--config",
        str(config),
        "--index",
        str(index),
        "--output",
        str(output),
        "--seed",
        "123",
        "--sensitivity",
        *extra,
    ]


def _stub_sensitivity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "pa_core.sim.sensitivity.one_factor_deltas", lambda *_args, **_kwargs: pd.DataFrame()
    )


def _install_fake_viz(monkeypatch: pytest.MonkeyPatch) -> None:
    _stub_sensitivity(monkeypatch)
    figure = object()
    viz = types.ModuleType("pa_core.viz")
    viz.risk_return = types.SimpleNamespace(make=lambda _df: figure)
    viz.sharpe_ladder = types.SimpleNamespace(make=lambda _df: figure)
    monkeypatch.setitem(sys.modules, "pa_core.viz", viz)
    monkeypatch.setattr(pa_core, "viz", viz)
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_args, **_kwargs: None)


@pytest.mark.parametrize(
    ("error_type", "expected"),
    [
        (RuntimeError, "Export packet failed: packet unavailable"),
        (ImportError, "Export packet failed due to missing dependency: packet unavailable"),
        (ValueError, "Export packet failed due to data or configuration issue: packet unavailable"),
        (OSError, "Export packet failed due to file system issue: packet unavailable"),
    ],
)
def test_single_run_packet_failure_reports_the_failure_class(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error_type: type[Exception],
    expected: str,
) -> None:
    """Packet failures must be specific and must finish the run cleanly."""
    monkeypatch.chdir(tmp_path)
    _install_fake_viz(monkeypatch)
    config, index, output = _write_single_run_config(tmp_path)

    def fail_packet(**_kwargs: object) -> tuple[Path, Path]:
        raise error_type("packet unavailable")

    monkeypatch.setattr("pa_core.reporting.export_packet.create_export_packet", fail_packet)

    with pytest.raises(SystemExit) as exc_info:
        main(_single_run_argv(config, index, output, "--packet"))

    assert exc_info.value.code == 1
    assert f"❌ {expected}" in capsys.readouterr().out
    assert not (tmp_path / "result.pptx").exists(), "failed packet export must not write a deck"


@pytest.mark.parametrize("error_type", [ValueError, TypeError])
def test_single_run_gif_conversion_error_is_reported(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error_type: type[Exception],
) -> None:
    """Invalid return arrays must not proceed to an animation export."""
    monkeypatch.chdir(tmp_path)
    _install_fake_viz(monkeypatch)
    config, index, output = _write_single_run_config(tmp_path)
    animation_make = Mock(name="animation.make")
    gif_export = Mock(name="write_figure_image")
    converter = Mock(name="safe_to_numpy", side_effect=error_type("not numeric"))
    monkeypatch.setattr(
        pa_core.viz, "animation", types.SimpleNamespace(make=animation_make), raising=False
    )
    monkeypatch.setattr(viz_export_backend, "write_figure_image", gif_export)
    # `pa_core.viz` is a fake module here, so the real utils module is patched by object, not by path.
    monkeypatch.setattr(viz_utils, "safe_to_numpy", converter)

    main(_single_run_argv(config, index, output, "--gif"))

    assert "❌ GIF export failed: Data conversion error - not numeric" in capsys.readouterr().out
    converter.assert_called_once()
    assert animation_make.call_count == 0, "Animation constructed after conversion failure"
    assert gif_export.call_count == 0, "GIF export called after conversion failure"
    assert output.is_file()


def test_single_run_dashboard_missing_file_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The dashboard path is checked before any launcher is invoked."""
    monkeypatch.chdir(tmp_path)
    _install_fake_viz(monkeypatch)
    config, index, output = _write_single_run_config(tmp_path)

    main(_single_run_argv(config, index, output, "--dashboard"))

    assert "❌ Dashboard launch failed: Dashboard file not found" in capsys.readouterr().out


def test_single_run_bundle_contains_the_completed_artifacts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The opt-in bundle records outputs after the normal run has completed."""
    monkeypatch.chdir(tmp_path)
    config, index, output = _write_single_run_config(tmp_path)
    bundle_dir = tmp_path / "bundle"
    monkeypatch.setattr("pa_core.cli.print_enhanced_summary", lambda *_args, **_kwargs: None)
    _stub_sensitivity(monkeypatch)

    main(_single_run_argv(config, index, output, "--bundle", str(bundle_dir)))

    metadata_path = bundle_dir / RunArtifactBundle._META_FILE
    assert metadata_path.is_file()
    metadata = json.loads(metadata_path.read_text())
    assert metadata["seed"] == 123
    assert metadata["index_hash"]
    assert metadata["config_path"] == RunArtifactBundle._CONFIG_FILE
    has_manifest = metadata.get("manifest_path") == RunArtifactBundle._MANIFEST_FILE
    assert has_manifest, "Missing completed manifest registration"
    outputs = metadata["outputs"]
    has_workbook = isinstance(outputs, dict) and set(outputs) == {output.name}
    assert has_workbook, "Missing completed workbook registration"

    # The manifest has its own registration, separate from the outputs mapping.
    # Compare independent hashes and source bytes before relying on bundle.verify().
    sources = {
        "config": (metadata["config_path"], config),
        "manifest": (metadata["manifest_path"], output.with_name("manifest.json")),
        "workbook": (outputs[output.name], output),
    }
    for name, (relative_path, source) in sources.items():
        artifact = bundle_dir / relative_path
        assert artifact.is_file(), f"Missing referenced {name} file: {relative_path}"
        assert source.is_file(), f"Missing CLI-produced {name} file: {source}"
        source_bytes = source.read_bytes()
        same_bytes = artifact.read_bytes() == source_bytes
        assert same_bytes, f"Bundle {name} differs from CLI-produced file"
        recorded_hash = (
            metadata["hashes"]["outputs"][output.name]
            if name == "workbook"
            else metadata["hashes"][name]
        )
        assert recorded_hash == hashlib.sha256(source_bytes).hexdigest(), f"Incorrect {name} hash"

    # Check every output reference, including any additional artifacts recorded by the CLI.
    for name, relative_path in outputs.items():
        artifact = bundle_dir / relative_path
        assert artifact.is_file(), f"Missing referenced output file: {name}"
        assert (
            metadata["hashes"]["outputs"][name] == hashlib.sha256(artifact.read_bytes()).hexdigest()
        )

    manifest = json.loads((bundle_dir / metadata["manifest_path"]).read_text())
    assert manifest["run_timing"]["ended_at"], "Bundle manifest was not finalized"
    assert manifest["data_files"][str(output)] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert not pd.read_excel(output, sheet_name="Summary").empty
    assert RunArtifactBundle.load(bundle_dir).verify()


def test_single_run_rejects_daily_index_before_simulation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Daily index data must be rejected before simulation or workbook creation."""
    monkeypatch.chdir(tmp_path)
    config, _, output = _write_single_run_config(tmp_path)
    index = tmp_path / "daily.csv"
    pd.DataFrame(
        {"Date": pd.date_range("2026-01-01", periods=10, freq="D"), "Monthly_TR": [0.01] * 10}
    ).to_csv(index, index=False)

    with pytest.raises(SystemExit, match="Expected monthly data, got daily"):
        main(_single_run_argv(config, index, output))

    assert not output.exists()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (subprocess.CalledProcessError(7, ["streamlit"]), "with exit code 7"),
        (ImportError("streamlit missing"), "Streamlit not available - streamlit missing"),
        (PermissionError("launch denied"), "System/permission error - launch denied"),
    ],
    ids=["exit-code", "dependency", "permission"],
)
def test_single_run_dashboard_launch_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    expected: str,
) -> None:
    """Dashboard launcher errors must be classified and reported without aborting outputs."""
    monkeypatch.chdir(tmp_path)
    _install_fake_viz(monkeypatch)
    config, index, output = _write_single_run_config(tmp_path)
    (tmp_path / "dashboard").mkdir()
    (tmp_path / "dashboard/app.py").write_text("# launcher fixture\n")
    calls = []
    real_run = subprocess.run

    def launch(command: list[str], **kwargs: object) -> object:
        if command[1:3] != ["-m", "streamlit"]:
            return real_run(command, **kwargs)
        calls.append((command, kwargs))
        raise error

    monkeypatch.setattr(subprocess, "run", launch)
    main(_single_run_argv(config, index, output, "--dashboard"))

    assert (
        f"❌ Dashboard launch failed{' ' if expected.startswith('with') else ': '}{expected}"
        in capsys.readouterr().out
    )
    assert calls == [
        (
            [sys.executable, "-m", "streamlit", "run", "dashboard/app.py"],
            {"check": True, "cwd": str(tmp_path)},
        )
    ]
    assert output.is_file()


@pytest.mark.parametrize(
    ("message", "expected"),
    [("Kaleido missing", "Chrome/Chromium required"), ("encoder failed", "encoder failed")],
    ids=["renderer", "encoder"],
)
def test_single_run_gif_export_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    message: str,
    expected: str,
) -> None:
    """When return conversion succeeds, GIF export errors are classified and reported."""
    monkeypatch.chdir(tmp_path)
    _install_fake_viz(monkeypatch)
    config, index, output = _write_single_run_config(tmp_path)
    animation = object()
    calls = []
    monkeypatch.setattr(
        pa_core.viz, "animation", types.SimpleNamespace(make=lambda _arr: animation), raising=False
    )

    def export(fig: object, path: Path, **kwargs: object) -> None:
        calls.append((fig, path, kwargs))
        raise RuntimeError(message)

    monkeypatch.setattr(viz_export_backend, "write_figure_image", export)
    main(_single_run_argv(config, index, output, "--gif"))

    assert f"❌ GIF export failed: {expected}" in capsys.readouterr().out
    assert calls == [(animation, Path("plots/paths.gif"), {"format": "gif"})]
    assert output.is_file()


def test_single_run_attribution_fallback_exports_totals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Detailed-attribution failures fall back to `_np.asarray` annualised totals."""
    monkeypatch.chdir(tmp_path)
    _stub_sensitivity(monkeypatch)
    config, index, output = _write_single_run_config(tmp_path, n_months=3)

    def unavailable(*_args: object) -> None:
        raise TypeError("detailed attribution unavailable")

    monkeypatch.setattr(
        "pa_core.reporting.attribution.compute_sleeve_return_attribution", unavailable
    )
    main(_single_run_argv(config, index, output))

    attribution = pd.read_excel(output, sheet_name="Attribution")
    assert set(attribution["Sub"]) == {"Total"}
    assert set(attribution["Agent"]) == set(pd.read_excel(output, sheet_name="Summary")["Agent"])
    assert attribution["Agent"].is_unique
    for row in attribution.itertuples():
        raw = pd.read_excel(output, sheet_name=row.Agent, index_col=0)
        assert raw.shape[1] == 3
        assert raw.to_numpy().sum() != pytest.approx(raw.to_numpy().mean())
        assert row.Return == pytest.approx(12 * raw.to_numpy().mean())


@pytest.mark.parametrize("fails", [False, True], ids=["export", "failure"])
def test_single_run_tradeoff_table(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fails: bool,
) -> None:
    """Trade-off sleeve suggestions export a top-N sheet or report computation failure."""
    monkeypatch.chdir(tmp_path)
    _stub_sensitivity(monkeypatch)
    config, index, output = _write_single_run_config(tmp_path)
    suggestions = pd.DataFrame({"external_pa_capital": [10.0, 20.0], "tracking_error": [0.1, 0.2]})
    calls = []

    def suggest(_cfg: object, _series: object, **kwargs: object) -> pd.DataFrame:
        calls.append(kwargs)
        if fails:
            raise ValueError("no tradeoff data")
        return suggestions

    monkeypatch.setattr("pa_core.sleeve_suggestor.suggest_sleeve_sizes", suggest)
    main(_single_run_argv(config, index, output, "--tradeoff-table", "--tradeoff-top", "1"))

    assert len(calls) == 1 and calls[0]["seed"] == 123
    if fails:
        assert "Trade-off table computation failed" in capsys.readouterr().out
        assert "SleeveTradeoffs" not in pd.ExcelFile(output).sheet_names
    else:
        actual = pd.read_excel(output, sheet_name="SleeveTradeoffs", index_col=0)
        pd.testing.assert_frame_equal(actual, suggestions.head(1), check_dtype=False)


@pytest.mark.parametrize("fails", [False, True], ids=["registered", "unavailable"])
def test_single_run_registry_is_optional(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    fails: bool,
) -> None:
    """Scenario registry registration logs failures without aborting the CLI output."""
    monkeypatch.chdir(tmp_path)
    _stub_sensitivity(monkeypatch)
    config, index, output = _write_single_run_config(tmp_path)
    calls = []

    def register(_cfg: object, _series: object, seed: int | None) -> str:
        calls.append(seed)
        if fails:
            raise OSError("registry offline")
        return "scenario-123"

    monkeypatch.setattr("pa_core.scenario_registry.register", register)
    main(_single_run_argv(config, index, output, "--register"))

    assert calls == [123]
    if fails:
        assert "Failed to register scenario: registry offline" in caplog.text
    else:
        assert "[REGISTRY] Scenario ID: scenario-123" in capsys.readouterr().out
    assert output.is_file()


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("grid_fallback:missing", "Optimizer unavailable; using grid fallback"),
        ("fallback_failed:invalid", "Optimizer failed without grid fallback"),
    ],
    ids=["grid-fallback", "failed-fallback"],
)
def test_single_run_suggestion_eof_aborts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    status: str,
    expected: str,
) -> None:
    """Interactive sleeve suggestion reports optimizer status and aborts cleanly on EOF."""
    monkeypatch.chdir(tmp_path)
    config, index, output = _write_single_run_config(tmp_path)
    monkeypatch.setattr(
        "pa_core.sleeve_suggestor.suggest_sleeve_sizes",
        lambda *_args, **_kwargs: pd.DataFrame({"optimizer_status": [status]}),
    )

    def no_input(_prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", no_input)
    main(_single_run_argv(config, index, output, "--suggest-sleeves"))

    text = capsys.readouterr().out
    assert expected in text
    assert "No selection provided. Aborting run." in text
    assert not output.exists()
