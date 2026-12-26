import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

yaml: Any = pytest.importorskip("yaml")

if importlib.util.find_spec("streamlit") is None:
    sys.modules.setdefault("streamlit", types.ModuleType("streamlit"))
if importlib.util.find_spec("pptx") is None:
    pptx_mod = types.ModuleType("pptx")
    pptx_util = types.ModuleType("pptx.util")
    pptx_mod.Presentation = object  # type: ignore[attr-defined]
    pptx_util.Inches = lambda x: x  # type: ignore[attr-defined]
    pptx_mod.util = pptx_util  # type: ignore[attr-defined]
    sys.modules.setdefault("pptx", pptx_mod)
    sys.modules.setdefault("pptx.util", pptx_util)

from pa_core.cli import main  # noqa: E402


@pytest.fixture(autouse=True)
def fast_parameter_sweep(monkeypatch):
    def _run_parameter_sweep(*_args, **_kwargs):
        return []

    def _export_sweep_results(*_args, **_kwargs):
        return None

    monkeypatch.setattr("pa_core.sweep.run_parameter_sweep", _run_parameter_sweep)
    monkeypatch.setattr("pa_core.reporting.sweep_excel.export_sweep_results", _export_sweep_results)


def test_manifest_written(tmp_path):
    cfg = {"N_SIMULATIONS": 1, "N_MONTHS": 1, "financing_mode": "broadcast"}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    idx_csv = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "out.xlsx"
    seed = 123

    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
            "--seed",
            str(seed),
        ]
    )

    manifest_path = out_file.with_name("manifest.json")
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert manifest["seed"] == seed
    assert manifest["config"]["N_SIMULATIONS"] == 1
    assert str(cfg_path) in manifest["data_files"]
    assert manifest["backend"] == "numpy"


def test_manifest_records_index_data_quality(tmp_path):
    cfg = {"N_SIMULATIONS": 1, "N_MONTHS": 1, "financing_mode": "broadcast"}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    idx_csv = tmp_path / "index.csv"
    idx_csv.write_text(
        "Date,Monthly_TR\n2020-01-31,0.01\n2020-02-29,0.02\n2020-03-31,0.03\n2020-04-30,#DIV/0!\n"
    )
    out_file = tmp_path / "out.xlsx"

    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--index-frequency",
            "monthly",
            "--output",
            str(out_file),
        ]
    )

    manifest = json.loads(out_file.with_name("manifest.json").read_text())
    assert manifest["data_quality"]["rows_in"] == 4
    assert manifest["data_quality"]["rows_dropped"] == 1
    assert manifest["data_quality"]["coerced_non_numeric"] == 1


def test_manifest_records_run_log(tmp_path, monkeypatch):
    cfg = {"N_SIMULATIONS": 1, "N_MONTHS": 1, "financing_mode": "broadcast"}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    idx_csv = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "out.xlsx"

    monkeypatch.chdir(tmp_path)
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
            "--log-json",
        ]
    )

    manifest = json.loads(out_file.with_name("manifest.json").read_text())
    run_log = Path(manifest["run_log"])
    if not run_log.is_absolute():
        run_log = tmp_path / run_log
    assert run_log.exists()


def test_manifest_records_config_hash(tmp_path):
    import hashlib

    cfg = {"N_SIMULATIONS": 1, "N_MONTHS": 1, "financing_mode": "broadcast"}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    idx_csv = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "out.xlsx"

    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
            "--seed",
            "123",
        ]
    )

    manifest = json.loads(out_file.with_name("manifest.json").read_text())
    expected = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    assert manifest["config_hash"] == expected


def test_manifest_hashes_startup_config_snapshot(tmp_path):
    import hashlib

    from pa_core.manifest import ManifestWriter

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"N_SIMULATIONS": 1, "N_MONTHS": 1}))
    config_snapshot = cfg_path.read_text()
    cfg_path.write_text(yaml.safe_dump({"N_SIMULATIONS": 999, "N_MONTHS": 1}))

    out = tmp_path / "manifest.json"
    ManifestWriter(out).write(
        config_path=cfg_path,
        config_snapshot=config_snapshot,
        data_files=[],
        seed=123,
        cli_args={"config": str(cfg_path)},
    )

    manifest = json.loads(out.read_text())
    assert manifest["config"]["N_SIMULATIONS"] == 1
    assert manifest["config_hash"] == hashlib.sha256(config_snapshot.encode()).hexdigest()


def test_manifest_hashes_startup_config_snapshot_bytes(tmp_path):
    import hashlib

    from pa_core.manifest import ManifestWriter

    cfg_path = tmp_path / "cfg.yaml"
    config_snapshot_bytes = b"N_SIMULATIONS: 1\r\nN_MONTHS: 1\r\n"
    cfg_path.write_bytes(config_snapshot_bytes)
    config_snapshot = config_snapshot_bytes.decode()
    cfg_path.write_text(yaml.safe_dump({"N_SIMULATIONS": 999, "N_MONTHS": 1}))

    out = tmp_path / "manifest.json"
    ManifestWriter(out).write(
        config_path=cfg_path,
        config_snapshot=config_snapshot,
        config_snapshot_bytes=config_snapshot_bytes,
        data_files=[],
        seed=123,
        cli_args={"config": str(cfg_path)},
    )

    manifest = json.loads(out.read_text())
    assert manifest["config"]["N_SIMULATIONS"] == 1
    assert manifest["config_hash"] == hashlib.sha256(config_snapshot_bytes).hexdigest()


def test_config_snapshot_read_failure_uses_manifest_file_fallback(tmp_path):
    import hashlib

    from pa_core.cli import _read_config_snapshot
    from pa_core.manifest import ManifestWriter

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_bytes(b"\xff\xfe")

    config_snapshot, config_snapshot_bytes = _read_config_snapshot(cfg_path)

    assert config_snapshot is None
    assert config_snapshot_bytes is None

    cfg_path.write_text(yaml.safe_dump({"N_SIMULATIONS": 2, "N_MONTHS": 1}))
    out = tmp_path / "manifest.json"

    ManifestWriter(out).write(
        config_path=cfg_path,
        config_snapshot=config_snapshot,
        config_snapshot_bytes=config_snapshot_bytes,
        data_files=[],
        seed=123,
        cli_args={"config": str(cfg_path)},
    )

    manifest = json.loads(out.read_text())
    assert manifest["config"]["N_SIMULATIONS"] == 2
    assert manifest["config_hash"] == hashlib.sha256(cfg_path.read_bytes()).hexdigest()


def test_manifest_warns_without_seed(tmp_path, recwarn):
    from pa_core.manifest import SEED_REPRODUCIBILITY_WARNING

    cfg = {"N_SIMULATIONS": 1, "N_MONTHS": 1, "financing_mode": "broadcast"}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    idx_csv = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"
    out_file = tmp_path / "out.xlsx"

    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file),
        ]
    )

    messages = [str(w.message) for w in recwarn.list]
    assert any(SEED_REPRODUCIBILITY_WARNING in m for m in messages)
    manifest = json.loads(out_file.with_name("manifest.json").read_text())
    assert manifest["seed"] is None


def test_manifest_records_seed_warning_on_repeated_seedless_runs(tmp_path):
    from pa_core.contracts import RUN_RECORD_FILENAME
    from pa_core.manifest import SEED_REPRODUCIBILITY_WARNING

    cfg = {"N_SIMULATIONS": 1, "N_MONTHS": 1, "financing_mode": "broadcast"}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    idx_csv = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"
    out_one = tmp_path / "run_one" / "out.xlsx"
    out_two = tmp_path / "run_two" / "out.xlsx"
    out_one.parent.mkdir()
    out_two.parent.mkdir()

    for out_file in (out_one, out_two):
        main(
            [
                "--config",
                str(cfg_path),
                "--index",
                str(idx_csv),
                "--output",
                str(out_file),
            ]
        )

    run_record = json.loads(out_two.with_name(RUN_RECORD_FILENAME).read_text())
    messages = [str(w.get("message", "")) for w in run_record["warnings"]]
    assert any(SEED_REPRODUCIBILITY_WARNING in message for message in messages)


def test_manifest_records_previous_run(tmp_path):
    cfg = {"N_SIMULATIONS": 1, "N_MONTHS": 1, "financing_mode": "broadcast"}
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    idx_csv = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"

    run1_dir = tmp_path / "run1"
    run1_dir.mkdir()
    out_file1 = run1_dir / "out.xlsx"
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file1),
        ]
    )
    manifest1 = out_file1.with_name("manifest.json")
    assert manifest1.exists()

    run2_dir = tmp_path / "run2"
    run2_dir.mkdir()
    out_file2 = run2_dir / "out.xlsx"
    main(
        [
            "--config",
            str(cfg_path),
            "--index",
            str(idx_csv),
            "--output",
            str(out_file2),
            "--prev-manifest",
            str(manifest1),
        ]
    )

    manifest2 = json.loads(out_file2.with_name("manifest.json").read_text())
    assert manifest2["previous_run"] == str(manifest1)


def test_manifest_output_resolution_missing_workbook_and_decoy(monkeypatch, tmp_path):
    from pa_core.manifest import load_manifest_summary, resolve_manifest_output_path

    prior_dir = tmp_path / "prior_workspace" / "runs" / "prior"
    prior_dir.mkdir(parents=True)
    other_cwd = tmp_path / "other_workspace"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    decoy_output = other_cwd / "runs" / "prior" / "Outputs.xlsx"
    decoy_output.parent.mkdir(parents=True)
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.99]}).to_excel(
        decoy_output, sheet_name="Summary", index=False
    )

    manifest_path = prior_dir / "manifest.json"
    manifest_data = {
        "artifact_paths": {"output": "Outputs.xlsx"},
        "cli_args": {"output": "runs/prior/Outputs.xlsx"},
    }

    resolved = resolve_manifest_output_path(manifest_data, manifest_path=manifest_path)
    assert resolved == prior_dir / "Outputs.xlsx"

    loaded, loaded_path = load_manifest_summary(manifest_data, manifest_path=manifest_path)
    assert loaded is None
    assert loaded_path == prior_dir / "Outputs.xlsx"

    # Unreadable workbook at the resolved artifact path propagates read errors.
    corrupt_workbook = prior_dir / "Outputs.xlsx"
    corrupt_workbook.write_text("corrupt-xlsx")
    with pytest.raises((OSError, ValueError)):
        load_manifest_summary(manifest_data, manifest_path=manifest_path)

    import zipfile
    import zlib

    corrupt_workbook.write_bytes(b"PK\x03\x04corruptzip")
    with pytest.raises(zipfile.BadZipFile):
        load_manifest_summary(manifest_data, manifest_path=manifest_path)

    seed_workbook = prior_dir / "seed.xlsx"
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]}).to_excel(
        seed_workbook, sheet_name="Summary", index=False
    )
    raw = bytearray(seed_workbook.read_bytes())
    marker = raw.find(b"xl/workbook.xml")
    assert marker != -1
    raw[marker + 20] ^= 0xFF
    corrupt_workbook.write_bytes(bytes(raw))
    seed_workbook.unlink()
    with pytest.raises(zlib.error):
        load_manifest_summary(manifest_data, manifest_path=manifest_path)

    # Valid workbook missing the Summary sheet raises ValueError instead of falling back to decoy.
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]}).to_excel(
        corrupt_workbook, sheet_name="Other", index=False
    )
    with pytest.raises(ValueError, match="Summary"):
        load_manifest_summary(manifest_data, manifest_path=manifest_path)

    # Relative manifest_path also resolves artifact_paths.output beside the manifest, not CWD decoy.
    expected_summary = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.02]})
    expected_summary.to_excel(corrupt_workbook, sheet_name="Summary", index=False)
    rel_manifest_path = Path("../prior_workspace/runs/prior/manifest.json")
    rel_loaded, rel_resolved = load_manifest_summary(manifest_data, manifest_path=rel_manifest_path)
    assert rel_resolved is not None
    assert rel_resolved.resolve() == corrupt_workbook.resolve()
    assert isinstance(rel_loaded, pd.DataFrame)
    pd.testing.assert_frame_equal(rel_loaded, expected_summary)

    padded_manifest = {"artifact_paths": {"output": "  Outputs.xlsx  "}}
    assert (
        resolve_manifest_output_path(padded_manifest, manifest_path=manifest_path)
        == prior_dir / "  Outputs.xlsx  "
    )


@pytest.mark.parametrize("output_name", ["Outputs.xlsx", "Outputs.xlsx "], ids=["plain", "space"])
def test_manifest_output_resolution_legacy_absolute_path(monkeypatch, tmp_path, output_name):
    from pa_core.manifest import load_manifest_summary, resolve_manifest_output_path

    legacy_dir = tmp_path / "legacy_run"
    legacy_dir.mkdir()
    legacy_output = legacy_dir / output_name
    expected_summary = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.031]})
    with legacy_output.open("wb") as workbook:
        expected_summary.to_excel(workbook, sheet_name="Summary", index=False)

    manifest_path = tmp_path / "moved_manifest_dir" / "manifest.json"
    manifest_path.parent.mkdir()
    legacy_manifest = {"cli_args": {"output": str(legacy_output)}}

    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    resolved = resolve_manifest_output_path(legacy_manifest, manifest_path=manifest_path)
    assert resolved == legacy_output

    loaded, loaded_path = load_manifest_summary(legacy_manifest, manifest_path=manifest_path)
    assert loaded_path == legacy_output
    assert isinstance(loaded, pd.DataFrame)
    pd.testing.assert_frame_equal(loaded, expected_summary)


def test_manifest_output_resolution_legacy_relative_subdir_fallback(tmp_path):
    """Regression test for legacy relative subdirectory cli_args.output fallback.
    
    When cli_args.output is a relative path like "results/Outputs.xlsx" but
    manifest_dir/results/Outputs.xlsx doesn't exist, fall back to manifest_dir/Outputs.xlsx.
    """
    from pa_core.manifest import resolve_manifest_output_path

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    manifest_path = results_dir / "manifest.json"
    
    # Manifest in results/ directory with cli_args.output = "results/Outputs.xlsx"
    # But we want to test the case where results/Outputs.xlsx doesn't exist
    # and we should fall back to results/Outputs.xlsx (just the filename in manifest_dir)
    
    # Actually, the test case is: manifest in results/, cli_args.output = "results/Outputs.xlsx"
    # The full path would be results/results/Outputs.xlsx which doesn't exist
    # So we should fall back to results/Outputs.xlsx
    
    manifest_data = {
        "cli_args": {"output": "results/Outputs.xlsx"},
    }
    
    resolved = resolve_manifest_output_path(manifest_data, manifest_path=manifest_path)
    # Should fall back to manifest_dir / output_path.name = results/Outputs.xlsx
    assert resolved == results_dir / "Outputs.xlsx"


def test_manifest_output_resolution_legacy_relative_subdir_no_fallback_needed(tmp_path):
    """Test that fallback doesn't happen when the full path exists."""
    from pa_core.manifest import resolve_manifest_output_path

    results_dir = tmp_path / "results"
    results_dir.mkdir()
    nested_results = results_dir / "results"
    nested_results.mkdir()
    output_file = nested_results / "Outputs.xlsx"
    output_file.write_text("test")
    
    manifest_path = results_dir / "manifest.json"
    manifest_data = {
        "cli_args": {"output": "results/Outputs.xlsx"},
    }
    
    resolved = resolve_manifest_output_path(manifest_data, manifest_path=manifest_path)
    # Should resolve to results/results/Outputs.xlsx since it exists
    assert resolved == nested_results / "Outputs.xlsx"
