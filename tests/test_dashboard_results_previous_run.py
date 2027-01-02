from __future__ import annotations

import json
import logging
import os
import runpy
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


def _load_results_module() -> dict[str, object]:
    module_name = "dashboard.pages.page_4_Results"
    module_path = str(Path("dashboard/pages/4_Results.py"))
    module_dict = runpy.run_path(module_path, run_name=module_name)
    if module_name not in sys.modules:
        module = types.ModuleType(module_name)
        module.__dict__.update(module_dict)
        sys.modules[module_name] = module
    return module_dict


def test_check_previous_run_availability_missing_field() -> None:
    module = _load_results_module()
    check = module["_check_previous_run_availability"]
    result = check({"seed": 7})

    assert result.available is False
    assert result.prior_manifest_path is None
    assert "missing artifact" in str(result.message).lower()
    assert "previous_run" in str(result.message)


def test_check_previous_run_availability_missing_file_path(tmp_path) -> None:
    module = _load_results_module()
    check = module["_check_previous_run_availability"]
    missing = tmp_path / "missing_manifest.json"
    result = check({"previous_run": str(missing)})

    assert result.available is False
    assert result.prior_manifest_path == missing
    assert str(missing) in str(result.message)
    assert "expected file path" in str(result.message).lower()


def test_check_previous_run_availability_unreadable_json(tmp_path) -> None:
    module = _load_results_module()
    check = module["_check_previous_run_availability"]
    invalid_manifest = tmp_path / "invalid_manifest.json"
    invalid_manifest.write_text("{broken-json")
    result = check({"previous_run": str(invalid_manifest)})

    assert result.available is False
    assert result.prior_manifest_path == invalid_manifest
    assert "unreadable artifact" in str(result.message).lower()
    assert str(invalid_manifest) in str(result.message)


def test_check_previous_run_availability_readable_manifest(tmp_path) -> None:
    module = _load_results_module()
    check = module["_check_previous_run_availability"]
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"monthly_TE": [0.02]}).to_excel(prior_output, sheet_name="Summary", index=False)
    prior_manifest = tmp_path / "prior_manifest.json"
    prior_manifest.write_text(json.dumps({"seed": 42, "cli_args": {"output": str(prior_output)}}))
    result = check({"previous_run": str(prior_manifest)})

    assert result.available is True
    assert result.prior_manifest_path == prior_manifest
    assert result.message is None


def test_check_previous_run_availability_missing_prior_summary(tmp_path) -> None:
    module = _load_results_module()
    check = module["_check_previous_run_availability"]
    prior_manifest = tmp_path / "prior_manifest.json"
    prior_manifest.write_text(json.dumps({"seed": 42, "cli_args": {"output": "missing.xlsx"}}))
    result = check({"previous_run": str(prior_manifest)})

    assert result.available is False
    assert result.prior_manifest_path == prior_manifest
    assert "missing prior output workbook" in str(result.message).lower()
    assert str(tmp_path / "missing.xlsx") in str(result.message)


def test_check_previous_run_availability_unreadable_prior_summary(tmp_path) -> None:
    module = _load_results_module()
    check = module["_check_previous_run_availability"]
    prior_output = tmp_path / "prior.xlsx"
    prior_output.write_text("not an excel workbook")
    prior_manifest = tmp_path / "prior_manifest.json"
    prior_manifest.write_text(json.dumps({"seed": 42, "cli_args": {"output": str(prior_output)}}))
    result = check({"previous_run": str(prior_manifest)})

    assert result.available is False
    assert result.prior_manifest_path == prior_manifest
    assert "unreadable prior output workbook" in str(result.message).lower()
    assert str(prior_output) in str(result.message)


def test_check_previous_run_availability_missing_prior_output_path(tmp_path) -> None:
    module = _load_results_module()
    check = module["_check_previous_run_availability"]
    prior_manifest = tmp_path / "prior_manifest.json"
    prior_manifest.write_text(json.dumps({"seed": 42, "cli_args": {}}))
    result = check({"previous_run": str(prior_manifest)})

    assert result.available is False
    assert result.prior_manifest_path == prior_manifest
    assert "missing `cli_args.output` path" in str(result.message)


class _FakeStreamlit:
    def __init__(self) -> None:
        self.subheaders: list[str] = []
        self.infos: list[str] = []

    def subheader(self, message: str) -> None:
        self.subheaders.append(message)

    def info(self, message: str) -> None:
        self.infos.append(message)


class _ResultsContainer:
    def __init__(self, sink: list[tuple[str, str]] | None = None) -> None:
        self._sink = sink

    def __enter__(self) -> "_ResultsContainer":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def metric(self, label: str, value: str, **_kwargs: object) -> None:
        if self._sink is not None:
            self._sink.append((str(label), str(value)))


class _ResultsStreamlit:
    def __init__(self) -> None:
        self.session_state: dict[str, object] = {}
        self.sidebar = self
        self.titles: list[str] = []
        self.plot_count = 0
        self.downloads: list[str] = []
        self.metrics: list[tuple[str, str]] = []
        self.captions: list[str] = []
        self.warnings: list[str] = []
        self.infos: list[str] = []
        self.selectboxes: list[tuple[str, list[str], str]] = []
        self.selectbox_value_keys: list[tuple[str, list[str], str]] = []
        self.subheaders: list[str] = []
        self.markdowns: list[str] = []
        self.dataframes: list[pd.DataFrame] = []
        self.button_requests: list[str] = []

    def title(self, value: str) -> None:
        self.titles.append(value)

    def caption(self, value: str) -> None:
        self.captions.append(str(value))

    def warning(self, value: str) -> None:
        self.warnings.append(str(value))

    def info(self, value: str) -> None:
        self.infos.append(str(value))

    def selectbox(
        self,
        label: str,
        options: list[str],
        index: int = 0,
        key: str | None = None,
        format_func: object | None = None,
        **_kwargs: object,
    ) -> str:
        chosen = (
            str(self.session_state[key])
            if key is not None and key in self.session_state
            else str(options[index])
        )
        if key is not None:
            self.session_state[key] = chosen
        if format_func is not None:
            display_options = [str(format_func(option)) for option in options]
        else:
            display_options = list(options)
        self.selectboxes.append((label, display_options, chosen))
        self.selectbox_value_keys.append((label, list(options), chosen))
        return chosen

    def slider(self, *_args: object, **kwargs: object) -> object:
        return kwargs.get("value", _args[-1])

    def multiselect(self, _label: str, _options: list[str], default: list[str]) -> list[str]:
        return default

    def number_input(self, *_args: object, **kwargs: object) -> object:
        return kwargs.get("value", _args[-1])

    def checkbox(self, *_args: object, **_kwargs: object) -> bool:
        return False

    def subheader(self, message: str) -> None:
        self.subheaders.append(str(message))

    def markdown(self, message: str, **_kwargs: object) -> None:
        self.markdowns.append(str(message))

    def columns(self, count: int) -> list[_ResultsContainer]:
        return [_ResultsContainer(self.metrics) for _ in range(count)]

    def tabs(self, names: list[str]) -> list[_ResultsContainer]:
        return [_ResultsContainer() for _ in names]

    def plotly_chart(self, *_args: object, **_kwargs: object) -> None:
        self.plot_count += 1

    def dataframe(self, frame: pd.DataFrame, **_kwargs: object) -> None:
        self.dataframes.append(frame.copy())

    def download_button(self, label: str, *_args: object, **_kwargs: object) -> None:
        self.downloads.append(label)

    def button(self, label: str, **_kwargs: object) -> bool:
        self.button_requests.append(str(label))
        return "Export Committee Packet" in str(label)


def _two_combination_summary(*, reverse: bool = False) -> pd.DataFrame:
    run0 = [
        {
            "Agent": "Base",
            "Combination": "Run0",
            "terminal_AnnReturn": 0.0500,
            "monthly_TE": 0.0000,
            "monthly_CVaR": -0.0250,
            "monthly_BreachProb": 0.0000,
        },
        {
            "Agent": "ActiveExt",
            "Combination": "Run0",
            "terminal_AnnReturn": 0.0120,
            "monthly_TE": 0.0040,
            "monthly_CVaR": -0.0200,
            "monthly_BreachProb": 0.0100,
        },
        {
            "Agent": "Total",
            "Combination": "Run0",
            "terminal_AnnReturn": 0.0620,
            "monthly_TE": 0.005798,
            "monthly_CVaR": -0.0310,
            "monthly_BreachProb": 0.0125,
        },
    ]
    run1 = [
        {
            "Agent": "Base",
            "Combination": "Run1",
            "terminal_AnnReturn": 0.0500,
            "monthly_TE": 0.0000,
            "monthly_CVaR": -0.0250,
            "monthly_BreachProb": 0.0000,
        },
        {
            "Agent": "ActiveExt",
            "Combination": "Run1",
            "terminal_AnnReturn": 0.0340,
            "monthly_TE": 0.0055,
            "monthly_CVaR": -0.0350,
            "monthly_BreachProb": 0.0160,
        },
        {
            "Agent": "Total",
            "Combination": "Run1",
            "terminal_AnnReturn": 0.0840,
            "monthly_TE": 0.006346,
            "monthly_CVaR": -0.0440,
            "monthly_BreachProb": 0.017917,
        },
    ]
    rows = run1 + run0 if reverse else run0 + run1
    return pd.DataFrame(rows)


def test_main_renders_data_and_export_controls(tmp_path) -> None:
    """Exercise the results page's normal, artifact-backed rendering path."""
    module = _load_results_module()
    main = module["main"]
    fake_st = _ResultsStreamlit()
    workbook = tmp_path / "results.xlsx"
    workbook.write_bytes(b"placeholder")
    summary = pd.DataFrame(
        {
            "monthly_TE": [0.01],
            "monthly_CVaR": [0.02],
            "monthly_BreachProb": [0.03],
            "Agent": ["Total"],
            "AnnReturn": [0.04],
        }
    )
    globals_ = main.__globals__
    globals_.update(
        {
            "st": fake_st,
            "render_settings_sidebar": lambda _default: (str(workbook), "theme.toml"),
            "apply_theme": lambda _theme: None,
            "load_results_workbook": lambda *_args, **_kwargs: (summary, None),
            "manifest_path_for_output": lambda _xlsx: tmp_path / "missing-manifest.json",
            "_render_explain_results": lambda **_kwargs: None,
            "_render_comparison_panel": lambda **_kwargs: None,
            "PLOTS": {"Headline": "headline"},
            "_get_plot_fn": lambda _name: lambda frame: {"rows": len(frame)},
            "render_png_download": lambda *_args, **_kwargs: None,
            "render_async_export_button": lambda *_args, **_kwargs: None,
        }
    )

    main()

    assert fake_st.titles == ["Results"]
    assert fake_st.plot_count == 1
    assert fake_st.downloads == ["Download XLSX"]


def test_main_reaches_comparison_panel_after_explain_panel_keyerror(tmp_path, caplog) -> None:
    """An escaping KeyError in Explain Results must not block _render_comparison_panel."""
    module = _load_results_module()
    main = module["main"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest = fixture["current_manifest"]
    prior_a_manifest = fixture["prior_a_manifest"]
    summary = fixture["summary"]
    current_output.write_bytes(b"placeholder")

    fake_st = _ResultsStreamlit()
    marker = "synthetic-results-page-explain-keyerror-2720"
    exc_str = str(KeyError(marker))
    comparison_calls: list[dict[str, object]] = []
    panel_render_calls: list[dict[str, object]] = []
    render_comparison = module["_render_comparison_panel"]

    def _capture_panel(**panel_kwargs: object) -> None:
        panel_render_calls.append(panel_kwargs)

    def _comparison_wrapper(**kwargs: object) -> object:
        comparison_calls.append(kwargs)
        return render_comparison(**{**kwargs, "render_panel": _capture_panel})

    def _raise_explain_keyerror(**_kwargs: object) -> None:
        raise KeyError(marker)

    _bind_main_globals(
        main,
        fake_st=fake_st,
        current_output=current_output,
        current_manifest=current_manifest,
        summary=summary,
        render_comparison_panel=_comparison_wrapper,
    )
    main.__globals__["_render_explain_results"] = module["_render_explain_results"]
    main.__globals__["render_explain_results_panel"] = _raise_explain_keyerror

    with caplog.at_level(logging.DEBUG, logger=module["logger"].name):
        main()

    assert len(comparison_calls) == 1
    assert comparison_calls[0]["chosen_prior"].manifest_path == prior_a_manifest.resolve()
    assert len(panel_render_calls) == 1
    assert "LLM Comparison" in fake_st.subheaders
    assert fake_st.plot_count == 1
    assert fake_st.downloads == ["Download XLSX"]
    assert any("KeyError" in warning for warning in fake_st.warnings)
    assert all("install" not in msg.lower() for msg in fake_st.warnings + fake_st.infos)
    assert all(marker not in msg and exc_str not in msg for msg in fake_st.warnings + fake_st.infos)
    assert len(caplog.records) == 1
    record = caplog.records[0]
    assert record.name == module["logger"].name
    assert record.levelno == logging.WARNING
    assert record.exc_info is None
    assert record.exc_text is None
    assert record.stack_info is None
    assert "KeyError" in record.getMessage()
    for log_field in (record.getMessage(), str(record.msg), repr(record.args), caplog.text):
        assert marker not in log_field
        assert exc_str not in log_field


def test_main_binds_cards_and_panels_to_selected_combination_in_both_row_orders(tmp_path) -> None:
    """Two-combination Summary renders identical cards in both row orders and updates on switch."""

    def _run_results(
        summary: pd.DataFrame, *, selected: str | None
    ) -> tuple[dict[str, str], dict[str, object], dict[str, object], _ResultsStreamlit]:
        module = _load_results_module()
        main = module["main"]
        fake_st = _ResultsStreamlit()
        workbook = tmp_path / "sweep_results.xlsx"
        workbook.write_bytes(b"placeholder")
        if selected is not None:
            fake_st.session_state[f"results_selected_combination::{workbook.resolve()}"] = selected
        explain_calls: dict[str, object] = {}
        compare_calls: dict[str, object] = {}
        main.__globals__.update(
            {
                "st": fake_st,
                "render_settings_sidebar": lambda _default: (str(workbook), "theme.toml"),
                "apply_theme": lambda _theme: None,
                "load_results_workbook": lambda *_args, **_kwargs: (summary, None),
                "manifest_path_for_output": lambda _xlsx: tmp_path / "missing-manifest.json",
                "_render_explain_results": lambda **kwargs: explain_calls.update(kwargs),
                "_render_comparison_panel": lambda **kwargs: compare_calls.update(kwargs),
                "PLOTS": {"Headline": "headline"},
                "_get_plot_fn": lambda _name: lambda frame: {"rows": len(frame)},
                "render_png_download": lambda *_args, **_kwargs: None,
                "render_async_export_button": lambda *_args, **_kwargs: None,
            }
        )
        main()
        return dict(fake_st.metrics), explain_calls, compare_calls, fake_st

    forward = _two_combination_summary(reverse=False)
    reversed_df = _two_combination_summary(reverse=True)

    # Default selection ("Run0") is identical across both row orders and never averages Overlay Total.
    cards_fwd_0, explain_fwd_0, compare_fwd_0, st_fwd_0 = _run_results(forward, selected=None)
    cards_rev_0, explain_rev_0, compare_rev_0, st_rev_0 = _run_results(reversed_df, selected=None)

    expected_run0 = {
        "Tracking Error": "0.58%",
        "monthly_CVaR": "-3.10%",
        "Breach Prob": "1.25%",
        "Overlay Total": "6.20%",
    }
    assert cards_fwd_0 == expected_run0
    assert cards_rev_0 == expected_run0
    assert st_fwd_0.selectboxes[0][:2] == ("Combination", ["Run0", "Run1"])
    assert st_rev_0.selectboxes[0][:2] == ("Combination", ["Run0", "Run1"])
    assert explain_fwd_0["combination"] == "Run0"
    assert explain_rev_0["combination"] == "Run0"
    assert compare_fwd_0["combination"] == "Run0"
    assert compare_rev_0["combination"] == "Run0"
    assert any("Run0" in caption for caption in st_fwd_0.captions)

    # Switching selection to "Run1" updates both return and risk cards identically across row orders.
    cards_fwd_1, explain_fwd_1, compare_fwd_1, st_fwd_1 = _run_results(forward, selected="Run1")
    cards_rev_1, explain_rev_1, compare_rev_1, _st_rev_1 = _run_results(
        reversed_df, selected="Run1"
    )

    expected_run1 = {
        "Tracking Error": "0.63%",
        "monthly_CVaR": "-4.40%",
        "Breach Prob": "1.79%",
        "Overlay Total": "8.40%",
    }
    assert cards_fwd_1 == expected_run1
    assert cards_rev_1 == expected_run1
    assert explain_fwd_1["combination"] == "Run1"
    assert explain_rev_1["combination"] == "Run1"
    assert compare_fwd_1["combination"] == "Run1"
    assert compare_rev_1["combination"] == "Run1"
    assert any("Run1" in caption for caption in st_fwd_1.captions)


def test_main_ambiguous_multi_total_without_combination_never_averages_or_picks_first(
    tmp_path,
) -> None:
    module = _load_results_module()
    main = module["main"]
    fake_st = _ResultsStreamlit()
    workbook = tmp_path / "ambiguous.xlsx"
    workbook.write_bytes(b"placeholder")
    ambiguous_summary = _two_combination_summary(reverse=False).drop(columns=["Combination"])
    main.__globals__.update(
        {
            "st": fake_st,
            "render_settings_sidebar": lambda _default: (str(workbook), "theme.toml"),
            "apply_theme": lambda _theme: None,
            "load_results_workbook": lambda *_args, **_kwargs: (ambiguous_summary, None),
            "manifest_path_for_output": lambda _xlsx: tmp_path / "missing-manifest.json",
            "_render_explain_results": lambda **_kwargs: None,
            "_render_comparison_panel": lambda **_kwargs: None,
            "PLOTS": {"Headline": "headline"},
            "_get_plot_fn": lambda _name: lambda frame: {"rows": len(frame)},
            "render_png_download": lambda *_args, **_kwargs: None,
            "render_async_export_button": lambda *_args, **_kwargs: None,
        }
    )

    main()

    assert dict(fake_st.metrics) == {
        "Tracking Error": "N/A",
        "monthly_CVaR": "N/A",
        "Breach Prob": "N/A",
        "Overlay Total": "N/A",
    }
    assert fake_st.warnings


def test_explain_panel_updates_cache_and_exports_when_combination_changes(monkeypatch) -> None:
    from test_dashboard_explain_results import FakeStreamlit

    import dashboard.components.explain_results as explain_module
    import pa_core.llm.result_explain as core_explain

    fake_st = FakeStreamlit(button_value=True)
    monkeypatch.setattr(explain_module, "st", fake_st)
    monkeypatch.setattr(
        explain_module, "explain_results_details", core_explain.explain_results_details
    )
    monkeypatch.setattr(explain_module, "default_api_key", lambda provider: "test-key")
    monkeypatch.setattr(explain_module, "resolve_api_key_input", lambda raw: raw)
    monkeypatch.setattr(
        explain_module,
        "resolve_llm_provider_config",
        lambda **kwargs: types.SimpleNamespace(
            provider_name="openai",
            model_name="gpt-4o-mini",
            credentials={"api_key": "test-key"},
        ),
    )
    prompts: list[str] = []
    monkeypatch.setattr(
        core_explain,
        "create_llm",
        lambda _cfg: types.SimpleNamespace(
            invoke=lambda prompt: (
                prompts.append(prompt)
                or types.SimpleNamespace(content=f"Narrative #{len(prompts)}")
            )
        ),
    )
    monkeypatch.setattr(core_explain, "_is_tracing_enabled", lambda enabled: False)
    monkeypatch.setattr(core_explain, "record_fleet_event", lambda *args, **kwargs: None)

    summary = _two_combination_summary(reverse=False)
    manifest = {"seed": 42, "run_name": "sweep-demo"}

    explain_module.render_explain_results_panel(
        summary_df=summary,
        manifest=manifest,
        xlsx_path="/tmp/SweepOutputs.xlsx",
        combination="Run0",
    )
    run0_downloads = list(fake_st.downloads)
    assert [item.file_name for item in run0_downloads] == [
        "explain_results_SweepOutputs_Run0.txt",
        "explain_results_SweepOutputs_Run0.json",
    ]
    run0_json = json.loads(run0_downloads[1].data)
    assert run0_json["combination"] == "Run0"
    assert run0_json["payload"]["metric_catalog"]["tracking_error"]["value"] == 0.005798

    # Switching selection invalidates the active cache view and exports the new point.
    fake_st.downloads.clear()
    fake_st.messages.clear()
    fake_st.button_value = False
    explain_module.render_explain_results_panel(
        summary_df=summary,
        manifest=manifest,
        xlsx_path="/tmp/SweepOutputs.xlsx",
        combination="Run1",
    )
    assert fake_st.downloads == []
    assert len(prompts) == 1

    fake_st.button_value = True
    explain_module.render_explain_results_panel(
        summary_df=summary,
        manifest=manifest,
        xlsx_path="/tmp/SweepOutputs.xlsx",
        combination="Run1",
    )
    assert len(prompts) == 2
    assert [item.file_name for item in fake_st.downloads] == [
        "explain_results_SweepOutputs_Run1.txt",
        "explain_results_SweepOutputs_Run1.json",
    ]
    run1_json = json.loads(fake_st.downloads[1].data)
    assert run1_json["combination"] == "Run1"
    assert run1_json["payload"]["metric_catalog"]["tracking_error"]["value"] == 0.006346
    assert run1_json["payload_fingerprint"] != run0_json["payload_fingerprint"]
    assert "Combination: Run1" in fake_st.downloads[0].data


def test_render_comparison_panel_calls_component_when_previous_run_readable(tmp_path) -> None:
    module = _load_results_module()
    render_comparison = module["_render_comparison_panel"]
    fake_st = _FakeStreamlit()
    render_comparison.__globals__["st"] = fake_st

    current_output = tmp_path / "current.xlsx"
    current_output.write_bytes(b"placeholder")
    prior_output = tmp_path / "prior.xlsx"
    pd.DataFrame({"monthly_TE": [0.02]}).to_excel(prior_output, sheet_name="Summary", index=False)
    prior_manifest = tmp_path / "prior_manifest.json"
    _write_valid_manifest(
        prior_manifest,
        timestamp="2026-01-01T00:00:00+00:00",
        seed=42,
        config={"N_SIMULATIONS": 1000},
        output_path=prior_output,
    )
    manifest_data = {"previous_run": str(prior_manifest)}
    summary_df = pd.DataFrame({"monthly_TE": [0.02]})
    captured: dict[str, object] = {}

    def _fake_render_panel(*, summary_df, manifest_data, run_key) -> None:
        captured["summary_df"] = summary_df
        captured["manifest_data"] = manifest_data
        captured["run_key"] = run_key

    chosen_prior = module["_resolve_chosen_prior_run"](prior_manifest)
    availability = render_comparison(
        summary=summary_df,
        manifest_data=manifest_data,
        xlsx=str(current_output),
        chosen_prior=chosen_prior,
        render_panel=_fake_render_panel,
    )

    assert availability.available is True
    assert captured["summary_df"] is summary_df
    assert captured["manifest_data"] == manifest_data
    assert captured["run_key"] == f"{current_output.resolve()}::{prior_manifest.resolve()}"
    assert fake_st.subheaders == ["LLM Comparison"]
    assert fake_st.infos == []


def _write_valid_manifest(
    manifest_path: Path,
    *,
    timestamp: str,
    seed: int,
    config: dict,
    output_path: Path,
    index_path: str = "data/index.csv",
    previous_run: str | None = None,
) -> None:
    payload = {
        "git_commit": "test",
        "timestamp": timestamp,
        "seed": seed,
        "config": config,
        "data_files": {index_path: "hash"},
        "cli_args": {"output": str(output_path), "index": index_path},
        "artifact_paths": {"output": output_path.name},
    }
    if previous_run is not None:
        payload["previous_run"] = previous_run
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload))


def _write_summary_workbook(path: Path, *, te: float) -> None:
    pd.DataFrame({"Agent": ["Total"], "monthly_TE": [te]}).to_excel(
        path, sheet_name="Summary", index=False
    )


def _comparison_fixture(tmp_path: Path, *, current_at_root: bool = False) -> dict[str, object]:
    runs_root = tmp_path / "runs"
    prior_dir = runs_root / "prior_a"
    alt_dir = runs_root / "prior_b"
    current_dir = tmp_path if current_at_root else runs_root / "current"
    for directory in (prior_dir, alt_dir, current_dir):
        directory.mkdir(parents=True, exist_ok=True)

    prior_a_output = prior_dir / "prior_a.xlsx"
    prior_b_output = alt_dir / "prior_b.xlsx"
    current_output = current_dir / "current.xlsx"
    _write_summary_workbook(prior_a_output, te=0.02)
    _write_summary_workbook(prior_b_output, te=0.05)
    _write_summary_workbook(current_output, te=0.03)

    prior_a_manifest = prior_dir / "manifest.json"
    prior_b_manifest = alt_dir / "manifest.json"
    current_manifest = current_dir / "manifest.json"
    _write_valid_manifest(
        prior_a_manifest,
        timestamp="2026-01-01T00:00:00+00:00",
        seed=42,
        config={"N_SIMULATIONS": 1000, "external_pa_capital": 200},
        output_path=prior_a_output,
    )
    _write_valid_manifest(
        prior_b_manifest,
        timestamp="2026-01-02T00:00:00+00:00",
        seed=99,
        config={"N_SIMULATIONS": 2000, "external_pa_capital": 300},
        output_path=prior_b_output,
    )
    _write_valid_manifest(
        current_manifest,
        timestamp="2026-01-03T00:00:00+00:00",
        seed=42,
        config={"N_SIMULATIONS": 1000, "external_pa_capital": 300},
        output_path=current_output,
        previous_run=str(prior_a_manifest),
    )

    summary = pd.DataFrame({"Agent": ["Total"], "monthly_TE": [0.03], "monthly_CVaR": [-0.04]})
    return {
        "current_output": current_output,
        "current_manifest": current_manifest,
        "prior_a_manifest": prior_a_manifest,
        "prior_b_manifest": prior_b_manifest,
        "summary": summary,
    }


def _session_prior_path(
    module: dict[str, object], current_output: Path, manifest_path: Path
) -> tuple[str, str]:
    session_key = module["_compare_with_session_key"](str(current_output))
    return session_key, str(manifest_path.resolve())


def _bind_main_globals(
    main: object,
    *,
    fake_st: _ResultsStreamlit,
    current_output: Path,
    current_manifest: Path,
    summary: pd.DataFrame,
    render_comparison_panel: object,
) -> None:
    main.__globals__.update(
        {
            "st": fake_st,
            "render_settings_sidebar": lambda _default: (str(current_output), "theme.toml"),
            "apply_theme": lambda _theme: None,
            "load_results_workbook": lambda *_args, **_kwargs: (summary, None),
            "manifest_path_for_output": lambda _xlsx: current_manifest,
            "_render_explain_results": lambda **_kwargs: None,
            "_render_comparison_panel": render_comparison_panel,
            "PLOTS": {"Headline": "headline"},
            "_get_plot_fn": lambda _name: lambda frame: {"rows": len(frame)},
            "render_png_download": lambda *_args, **_kwargs: None,
            "render_async_export_button": lambda *_args, **_kwargs: None,
        }
    )


def test_chosen_run_drives_tables_panel_and_packet(tmp_path, monkeypatch) -> None:
    import asyncio

    import pa_core.reporting.export_packet as export_packet

    module = _load_results_module()
    main = module["main"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest = fixture["current_manifest"]
    prior_b_manifest = fixture["prior_b_manifest"]
    summary = fixture["summary"]
    current_output.write_bytes(b"placeholder")

    fake_st = _ResultsStreamlit()
    session_key, prior_path = _session_prior_path(module, current_output, prior_b_manifest)
    fake_st.session_state[session_key] = prior_path

    packet_kwargs: dict[str, object] = {}

    async def _capture_packet(**kwargs: object) -> tuple[str, str]:
        packet_kwargs.update(kwargs)
        return ("packet.pptx", "packet.xlsx")

    monkeypatch.setattr(export_packet, "create_export_packet_async", _capture_packet)

    def _run_export_button(_st_obj: object, *, factory, **_kwargs: object) -> None:
        asyncio.run(factory())

    render_comparison = module["_render_comparison_panel"]
    captured_panel: dict[str, object] = {}
    panel_render_kwargs: dict[str, object] = {}

    def _capture_render_panel(**panel_kwargs: object) -> None:
        panel_render_kwargs.update(panel_kwargs)

    def _render_compare_wrapper(**kwargs: object) -> object:
        captured_panel.update(kwargs)
        return render_comparison(
            **{**kwargs, "render_panel": _capture_render_panel},
        )

    _bind_main_globals(
        main,
        fake_st=fake_st,
        current_output=current_output,
        current_manifest=current_manifest,
        summary=summary,
        render_comparison_panel=_render_compare_wrapper,
    )
    main.__globals__["render_async_export_button"] = _run_export_button

    main()

    metric_tables = [frame for frame in fake_st.dataframes if "Metric" in frame.columns]
    assert metric_tables
    assert metric_tables[0].loc[0, "Previous"] == pytest.approx(0.05)
    config_tables = [frame for frame in fake_st.dataframes if "Parameter" in frame.columns]
    assert config_tables
    n_sims = config_tables[0].loc[config_tables[0]["Parameter"] == "N_SIMULATIONS"].iloc[0]
    assert n_sims["Previous"] == 2000
    assert n_sims["Current"] == 1000
    assert captured_panel["chosen_prior"].manifest_path == prior_b_manifest.resolve()
    assert panel_render_kwargs["prior_manifest_data"] == json.loads(prior_b_manifest.read_text())
    assert panel_render_kwargs["prior_summary_df"] is not None
    assert panel_render_kwargs["prior_summary_df"]["monthly_TE"].iloc[0] == pytest.approx(0.05)
    assert packet_kwargs["prev_manifest"] == json.loads(prior_b_manifest.read_text())
    assert packet_kwargs["prev_summary_df"] is not None
    assert packet_kwargs["prev_summary_df"]["monthly_TE"].iloc[0] == pytest.approx(0.05)


def test_chosen_compare_with_run_json_download_uses_selected_manifest_paths(
    tmp_path, monkeypatch
) -> None:
    from contextlib import nullcontext

    from test_dashboard_comparison_llm import FakeStreamlit

    import dashboard.components.comparison_llm as comparison_module
    import pa_core.llm.compare_runs as backend
    from dashboard.components import llm_settings

    module = _load_results_module()
    render_comparison_panel = module["_render_comparison_panel"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest = json.loads(fixture["current_manifest"].read_text())
    prior_a_manifest = fixture["prior_a_manifest"]
    prior_b_manifest = fixture["prior_b_manifest"]
    summary = fixture["summary"]
    current_output.write_bytes(b"placeholder")

    fake_st = FakeStreamlit(button_value=True)
    render_comparison_panel.__globals__["st"] = fake_st
    monkeypatch.setattr(comparison_module, "st", fake_st)
    monkeypatch.setattr(comparison_module, "compare_runs", backend.compare_runs)
    monkeypatch.setattr(
        llm_settings,
        "read_secret",
        {"PA_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "synthetic-openai-secret"}.get,
    )
    monkeypatch.setattr(backend, "langsmith_tracing_context", lambda **kwargs: nullcontext())
    monkeypatch.setattr(
        backend,
        "_invoke_comparison_llm",
        lambda prompt, **kwargs: "Selected prior comparison narrative.",
    )

    fleet_events: list[object] = []
    monkeypatch.setattr(backend, "record_fleet_event", fleet_events.append)
    before_prior_a = prior_a_manifest.read_text()
    before_prior_b = prior_b_manifest.read_text()
    before_current = fixture["current_manifest"].read_text()

    def _run_for_selected(manifest_path: Path) -> dict[str, object]:
        fake_st.button_value = True
        fake_st.messages.clear()
        fake_st.downloads.clear()
        fleet_events.clear()
        session_key, prior_path = _session_prior_path(module, current_output, manifest_path)
        fake_st.session_state[session_key] = prior_path
        chosen_prior = module["_resolve_chosen_prior_run"](manifest_path)
        render_comparison_panel(
            summary=summary,
            manifest_data=current_manifest,
            xlsx=str(current_output),
            chosen_prior=chosen_prior,
            render_panel=comparison_module.render_comparison_llm_panel,
        )
        json_export = next(item for item in fake_st.downloads if item.mime == "application/json")
        return json.loads(json_export.data)

    json_b = _run_for_selected(prior_b_manifest)
    assert json_b["prior_manifest_path"] == str(prior_b_manifest.resolve())
    assert json_b["prior_summary_path"] == str((prior_b_manifest.parent / "prior_b.xlsx").resolve())
    assert json_b["metric_catalog_b"]["monthly_TE"] == pytest.approx(0.05)
    assert fleet_events[0].extra["prior_manifest_path"] == str(prior_b_manifest.resolve())
    assert fleet_events[0].artifact_ref == str((prior_b_manifest.parent / "prior_b.xlsx").resolve())

    json_a = _run_for_selected(prior_a_manifest)
    assert json_a["prior_manifest_path"] == str(prior_a_manifest.resolve())
    assert json_a["prior_summary_path"] == str((prior_a_manifest.parent / "prior_a.xlsx").resolve())
    assert json_a["metric_catalog_b"]["monthly_TE"] == pytest.approx(0.02)
    assert prior_a_manifest.read_text() == before_prior_a
    assert prior_b_manifest.read_text() == before_prior_b
    assert fixture["current_manifest"].read_text() == before_current


def test_choosing_another_run_changes_the_table(tmp_path) -> None:
    module = _load_results_module()
    main = module["main"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest = fixture["current_manifest"]
    prior_a_manifest = fixture["prior_a_manifest"]
    prior_b_manifest = fixture["prior_b_manifest"]
    summary = fixture["summary"]
    current_output.write_bytes(b"placeholder")

    def _metric_previous_for(manifest_path: Path) -> float:
        fake_st = _ResultsStreamlit()
        session_key, prior_path = _session_prior_path(module, current_output, manifest_path)
        fake_st.session_state[session_key] = prior_path
        _bind_main_globals(
            main,
            fake_st=fake_st,
            current_output=current_output,
            current_manifest=current_manifest,
            summary=summary,
            render_comparison_panel=lambda **_kwargs: None,
        )
        main()
        metric_tables = [frame for frame in fake_st.dataframes if "Metric" in frame.columns]
        assert metric_tables
        return float(metric_tables[0].loc[0, "Previous"])

    assert _metric_previous_for(prior_a_manifest) == pytest.approx(0.02)
    assert _metric_previous_for(prior_b_manifest) == pytest.approx(0.05)
    assert _metric_previous_for(prior_a_manifest) != _metric_previous_for(prior_b_manifest)


def test_different_seed_is_named(tmp_path) -> None:
    module = _load_results_module()
    main = module["main"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest = fixture["current_manifest"]
    prior_b_manifest = fixture["prior_b_manifest"]
    summary = fixture["summary"]

    fake_st = _ResultsStreamlit()
    session_key, prior_path = _session_prior_path(module, current_output, prior_b_manifest)
    fake_st.session_state[session_key] = prior_path
    current_output.write_bytes(b"placeholder")

    _bind_main_globals(
        main,
        fake_st=fake_st,
        current_output=current_output,
        current_manifest=current_manifest,
        summary=summary,
        render_comparison_panel=lambda **_kwargs: None,
    )

    main()

    assert any("Seed differs between runs" in message for message in fake_st.markdowns)


def test_manifests_are_not_changed(tmp_path) -> None:
    module = _load_results_module()
    main = module["main"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest = fixture["current_manifest"]
    prior_a_manifest = fixture["prior_a_manifest"]
    summary = fixture["summary"]

    before_current = current_manifest.read_text()
    before_prior = prior_a_manifest.read_text()

    fake_st = _ResultsStreamlit()
    session_key, prior_path = _session_prior_path(module, current_output, prior_a_manifest)
    fake_st.session_state[session_key] = prior_path
    current_output.write_bytes(b"placeholder")

    _bind_main_globals(
        main,
        fake_st=fake_st,
        current_output=current_output,
        current_manifest=current_manifest,
        summary=summary,
        render_comparison_panel=lambda **_kwargs: None,
    )

    main()

    assert current_manifest.read_text() == before_current
    assert prior_a_manifest.read_text() == before_prior


def test_discover_earlier_run_options_does_not_scan_root_or_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    from pa_core.contracts import manifest_path_for_output

    module = _load_results_module()
    discover = module["_discover_earlier_run_options"]

    fake_home = tmp_path / "home"
    downloads_dir = fake_home / "Downloads"
    repo_dir = fake_home / "repo"
    unrelated_dir = fake_home / "Documents" / "unrelated_project"
    repo_prior_dir = repo_dir / "runs" / "prior_run"
    for directory in (downloads_dir, repo_dir, unrelated_dir, repo_prior_dir):
        directory.mkdir(parents=True)

    unrelated_output = unrelated_dir / "other.xlsx"
    _write_summary_workbook(unrelated_output, te=0.01)
    unrelated_manifest = unrelated_dir / "manifest.json"
    _write_valid_manifest(
        unrelated_manifest,
        timestamp="2026-01-01T00:00:00+00:00",
        seed=1,
        config={"N_SIMULATIONS": 100},
        output_path=unrelated_output,
    )

    repo_prior_output = repo_prior_dir / "prior.xlsx"
    _write_summary_workbook(repo_prior_output, te=0.02)
    repo_prior_manifest = repo_prior_dir / "manifest.json"
    _write_valid_manifest(
        repo_prior_manifest,
        timestamp="2026-01-02T00:00:00+00:00",
        seed=2,
        config={"N_SIMULATIONS": 200},
        output_path=repo_prior_output,
    )

    current_manifest_payload = {
        "git_commit": "test",
        "timestamp": "2026-01-03T00:00:00+00:00",
        "seed": 42,
        "config": {"N_SIMULATIONS": 1000},
        "data_files": {"data/index.csv": "hash"},
        "cli_args": {"output": "Outputs.xlsx", "index": "data/index.csv"},
    }

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    resolved_root = Path("/").resolve()
    resolved_home = fake_home.resolve()
    forbidden_roots = {resolved_root, resolved_home}
    scanned_roots: list[Path] = []

    real_rglob = Path.rglob
    real_glob = Path.glob
    real_iterdir = Path.iterdir
    real_scandir = os.scandir
    real_walk = os.walk
    real_listdir = os.listdir

    class _EmptyScandir:
        def __enter__(self) -> list[object]:
            return []

        def __exit__(self, *_args: object) -> bool:
            return False

        def __iter__(self):
            return iter(())

        def close(self) -> None:
            return None

    def _record_and_check(path: str | os.PathLike[str]) -> bool:
        resolved = Path(path).expanduser().resolve()
        scanned_roots.append(resolved)
        return resolved in forbidden_roots

    def _spy_rglob(self: Path, pattern: str, *args: object, **kwargs: object):
        if _record_and_check(self):
            return iter(())
        return real_rglob(self, pattern, *args, **kwargs)

    def _spy_glob(self: Path, pattern: str, *args: object, **kwargs: object):
        if _record_and_check(self):
            return iter(())
        return real_glob(self, pattern, *args, **kwargs)

    def _spy_iterdir(self: Path):
        if _record_and_check(self):
            return iter(())
        return real_iterdir(self)

    def _spy_scandir(path: str | os.PathLike[str] = "."):
        if _record_and_check(path):
            return _EmptyScandir()
        return real_scandir(path)

    def _spy_walk(top: str | os.PathLike[str], *args: object, **kwargs: object):
        if _record_and_check(top):
            return iter(())
        return real_walk(top, *args, **kwargs)

    def _spy_listdir(path: str | os.PathLike[str] = "."):
        if _record_and_check(path):
            return []
        return real_listdir(path)

    monkeypatch.setattr(Path, "rglob", _spy_rglob)
    monkeypatch.setattr(Path, "glob", _spy_glob)
    monkeypatch.setattr(Path, "iterdir", _spy_iterdir)
    monkeypatch.setattr(os, "scandir", _spy_scandir)
    monkeypatch.setattr(os, "walk", _spy_walk)
    monkeypatch.setattr(os, "listdir", _spy_listdir)

    # 1. /tmp/Outputs.xlsx must not scan / or /tmp
    scanned_roots.clear()
    tmp_manifest_path = manifest_path_for_output("/tmp/Outputs.xlsx")
    discover(tmp_manifest_path, current_manifest_payload)
    assert resolved_root not in scanned_roots
    assert Path("/tmp").resolve() not in scanned_roots

    # 2. ~/Downloads/Outputs.xlsx must not scan the user's home directory
    scanned_roots.clear()
    downloads_manifest_path = manifest_path_for_output("~/Downloads/Outputs.xlsx")
    downloads_options = discover(downloads_manifest_path, current_manifest_payload)
    assert resolved_home not in scanned_roots
    assert all(opt.manifest_path != unrelated_manifest.resolve() for opt in downloads_options)

    # 3. Absolute path to ~/repo/Outputs.xlsx must not scan home, but still finds repo/runs/*
    scanned_roots.clear()
    repo_manifest_path = manifest_path_for_output(str(repo_dir / "Outputs.xlsx"))
    repo_options = discover(repo_manifest_path, current_manifest_payload)
    assert resolved_home not in scanned_roots
    assert all(opt.manifest_path != unrelated_manifest.resolve() for opt in repo_options)
    assert [opt.manifest_path for opt in repo_options] == [repo_prior_manifest.resolve()]


def test_discover_earlier_run_options_bounds_depth_skips_ignored_and_preserves_previous_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pa_core.contracts import manifest_path_for_output

    module = _load_results_module()
    discover = module["_discover_earlier_run_options"]

    fake_home = tmp_path / "home"
    repo_dir = fake_home / "repo"
    hidden_dir = repo_dir / ".venv" / "prior"
    ignored_dir = repo_dir / "node_modules" / "prior"
    too_deep_dir = repo_dir / "a" / "b" / "c"
    explicit_prior_dir = tmp_path / "external_prior"
    for directory in (hidden_dir, ignored_dir, too_deep_dir, explicit_prior_dir):
        directory.mkdir(parents=True)

    for idx, directory in enumerate((hidden_dir, ignored_dir, too_deep_dir), start=1):
        out = directory / f"ignored_{idx}.xlsx"
        _write_summary_workbook(out, te=0.01 * idx)
        _write_valid_manifest(
            directory / "manifest.json",
            timestamp=f"2026-01-0{idx}T00:00:00+00:00",
            seed=idx,
            config={"N_SIMULATIONS": 100},
            output_path=out,
        )

    symlink_target = fake_home / "linked_elsewhere"
    symlink_target.mkdir(parents=True)
    linked_out = symlink_target / "linked.xlsx"
    _write_summary_workbook(linked_out, te=0.04)
    _write_valid_manifest(
        symlink_target / "manifest.json",
        timestamp="2026-01-02T00:00:00+00:00",
        seed=4,
        config={"N_SIMULATIONS": 100},
        output_path=linked_out,
    )
    (repo_dir / "symlink_to_outside").symlink_to(symlink_target, target_is_directory=True)

    explicit_out = explicit_prior_dir / "explicit.xlsx"
    _write_summary_workbook(explicit_out, te=0.02)
    explicit_manifest = explicit_prior_dir / "manifest.json"
    _write_valid_manifest(
        explicit_manifest,
        timestamp="2026-01-02T00:00:00+00:00",
        seed=7,
        config={"N_SIMULATIONS": 500},
        output_path=explicit_out,
    )

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    current_manifest_payload = {
        "git_commit": "test",
        "timestamp": "2026-01-05T00:00:00+00:00",
        "seed": 42,
        "config": {"N_SIMULATIONS": 1000},
        "data_files": {"data/index.csv": "hash"},
        "cli_args": {"output": "Outputs.xlsx", "index": "data/index.csv"},
    }

    # Hidden, ignored, symlinked, and too-deep manifests must not be discovered.
    assert (
        discover(manifest_path_for_output(str(repo_dir / "Outputs.xlsx")), current_manifest_payload)
        == []
    )

    # Explicit previous_run still works even for /tmp/Outputs.xlsx where directory scanning is skipped.
    payload_with_prev = {**current_manifest_payload, "previous_run": str(explicit_manifest)}
    tmp_options = discover(manifest_path_for_output("/tmp/Outputs.xlsx"), payload_with_prev)
    assert [opt.manifest_path for opt in tmp_options] == [explicit_manifest.resolve()]


def test_render_compare_with_selector_caches_discovery_across_reruns(
    tmp_path: Path,
) -> None:
    module = _load_results_module()
    render_selector = module["_render_compare_with_selector"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest_path = fixture["current_manifest"]
    current_manifest = json.loads(current_manifest_path.read_text())

    fake_st = _ResultsStreamlit()
    real_discover = module["_discover_earlier_run_options"]
    calls = 0

    def _counting_discover(manifest_path: Path, manifest: dict):
        nonlocal calls
        calls += 1
        return real_discover(manifest_path, manifest)

    render_selector.__globals__["st"] = fake_st
    render_selector.__globals__["_discover_earlier_run_options"] = _counting_discover

    first = render_selector(
        xlsx=str(current_output),
        manifest_data=current_manifest,
        current_manifest_path=current_manifest_path,
    )
    second = render_selector(
        xlsx=str(current_output),
        manifest_data=current_manifest,
        current_manifest_path=current_manifest_path,
    )

    assert calls == 1
    assert first == second == fixture["prior_a_manifest"].resolve()


def _compare_with_app(render_selector, xlsx, manifest_data, manifest_path) -> None:
    import streamlit as st

    chosen = render_selector(
        xlsx=xlsx, manifest_data=manifest_data, current_manifest_path=manifest_path
    )
    st.text(str(chosen))


def test_compare_with_restores_saved_label_from_before_main_merge(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    fixture = _comparison_fixture(tmp_path)
    current_output = str(fixture["current_output"])
    current_manifest_path = fixture["current_manifest"]
    module = _load_results_module()
    session_key = module["_compare_with_session_key"](current_output)
    app = AppTest.from_function(
        _compare_with_app,
        args=(
            module["_render_compare_with_selector"],
            current_output,
            json.loads(current_manifest_path.read_text()),
            current_manifest_path,
        ),
    )
    saved_label = "2026-01-02 00:00 UTC — prior_b.xlsx"
    app.session_state[session_key] = saved_label
    app.run()

    selected_path = str(fixture["prior_b_manifest"].resolve())
    assert not app.exception
    assert saved_label in app.selectbox[0].options
    assert app.session_state[session_key] == selected_path
    assert app.text[0].value == selected_path


def test_compare_with_reports_capital_change_between_seeded_cli_runs(tmp_path: Path) -> None:
    import yaml
    from streamlit.testing.v1 import AppTest

    from pa_core.pa import main as run_cli
    from pa_core.reporting.run_diff import build_run_diff

    index_path = Path(__file__).resolve().parents[1] / "data" / "sp500tr_fred_divyield.csv"
    for capital in (200, 300):
        run_dir = tmp_path / f"run{capital}"
        run_dir.mkdir()
        config_path = run_dir / "scenario.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    "N_SIMULATIONS": 8,
                    "N_MONTHS": 3,
                    "financing_mode": "broadcast",
                    "analysis_mode": "single_with_sensitivity",
                    "external_pa_capital": capital,
                }
            )
        )
        run_cli(
            [
                "run",
                "--seed",
                "42",
                "--config",
                str(config_path),
                "--index",
                str(index_path),
                "--output",
                str(run_dir / "results.xlsx"),
            ]
        )

    module = _load_results_module()
    current_output = tmp_path / "run300" / "results.xlsx"
    current_manifest_path = current_output.with_name("manifest.json")
    current_manifest = json.loads(current_manifest_path.read_text())
    prior_manifest_path = (tmp_path / "run200" / "manifest.json").resolve()
    app = AppTest.from_function(
        _compare_with_app,
        args=(
            module["_render_compare_with_selector"],
            str(current_output),
            current_manifest,
            current_manifest_path,
        ),
    ).run()
    assert not app.exception
    assert app.selectbox[0].value == "None"
    assert len(app.selectbox[0].options) == 2
    app.selectbox[0].set_value(str(prior_manifest_path)).run()
    assert not app.exception
    assert app.text[0].value == str(prior_manifest_path)

    prior = module["_resolve_chosen_prior_run"](Path(app.text[0].value))
    assert prior.manifest["seed"] == current_manifest["seed"] == 42
    assert prior.summary is not None and not prior.summary.empty
    config_diff, _ = build_run_diff(
        current_manifest,
        prior.manifest,
        pd.read_excel(current_output, sheet_name="Summary"),
        prior.summary,
    )
    capital_diff = config_diff.set_index("Parameter").loc["external_pa_capital"]
    assert tuple(capital_diff[["Current", "Previous", "Delta"]]) == (300, 200, 100)


def test_render_run_comparison_tables_matches_build_run_diff_sweep_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pa_core.reporting.run_diff import build_run_diff
    from tests.test_reporting_run_diff import _seed42_reversed_theta_extpa_summaries

    module = _load_results_module()
    current_summary, prior_summary, current_manifest, prior_manifest = (
        _seed42_reversed_theta_extpa_summaries()
    )
    expected_cfg, expected_metric = build_run_diff(
        current_manifest,
        prior_manifest,
        current_summary,
        prior_summary,
    )
    shown: list[pd.DataFrame] = []

    class _StubStreamlit:
        @staticmethod
        def markdown(_text: str) -> None:
            return None

        @staticmethod
        def subheader(_text: str) -> None:
            return None

        @staticmethod
        def dataframe(frame: pd.DataFrame, **_kwargs: object) -> None:
            shown.append(frame.copy())

    render_tables = module["_render_run_comparison_tables"]
    monkeypatch.setitem(render_tables.__globals__, "st", _StubStreamlit())
    chosen_prior = module["_ChosenPriorRun"](None, prior_manifest, prior_summary)
    cfg_shown, metric_shown = render_tables(
        summary=current_summary,
        manifest_data=current_manifest,
        chosen_prior=chosen_prior,
    )
    assert cfg_shown is not None and metric_shown is not None
    assert len(shown) == 2
    pd.testing.assert_frame_equal(
        cfg_shown.reset_index(drop=True), expected_cfg.reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        metric_shown.reset_index(drop=True), expected_metric.reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(shown[0].reset_index(drop=True), cfg_shown.reset_index(drop=True))
    pd.testing.assert_frame_equal(
        shown[1].reset_index(drop=True), metric_shown.reset_index(drop=True)
    )
    total_te = metric_shown[
        (metric_shown["Metric"] == "monthly_TE") & (metric_shown["Agent"] == "Total")
    ]
    assert (total_te["Delta"].abs() < 1e-12).all()


def test_compare_with_refreshes_cached_label_when_explicit_manifest_changes(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    fixture = _comparison_fixture(tmp_path)
    current_manifest_path = fixture["current_manifest"]
    current_manifest = json.loads(current_manifest_path.read_text())
    explicit_manifest = fixture["prior_a_manifest"].resolve()

    app = AppTest.from_function(
        _compare_with_app,
        args=(
            _load_results_module()["_render_compare_with_selector"],
            str(fixture["current_output"]),
            current_manifest,
            current_manifest_path,
        ),
    ).run()
    assert not app.exception
    original_label = "2026-01-01 00:00 UTC — prior_a.xlsx"
    assert original_label in app.selectbox[0].options

    prior_stat = explicit_manifest.stat()
    prior_payload = json.loads(explicit_manifest.read_text())
    prior_payload["timestamp"] = "2026-01-01T01:00:00+00:00"
    explicit_manifest.write_text(json.dumps(prior_payload))
    os.utime(explicit_manifest, ns=(prior_stat.st_atime_ns, prior_stat.st_mtime_ns + 1_000_000_000))
    app.run()

    assert not app.exception
    assert original_label not in app.selectbox[0].options
    assert "2026-01-01 01:00 UTC — prior_a.xlsx" in app.selectbox[0].options
    assert app.selectbox[0].value == str(explicit_manifest)
    assert app.text[0].value == str(explicit_manifest)


@pytest.mark.parametrize("selected_discovered", [False, True], ids=["default", "manual-selection"])
def test_compare_with_refreshes_cache_when_explicit_manifest_link_is_retargeted(
    tmp_path: Path, selected_discovered: bool
) -> None:
    from streamlit.testing.v1 import AppTest

    fixture = _comparison_fixture(tmp_path)
    current_path = fixture["current_manifest"]
    current = json.loads(current_path.read_text())
    external_dir = tmp_path / "external"
    first = external_dir / "manifest-a.json"
    second = external_dir / "manifest-b.json"
    for manifest, output in ((first, "external-a.xlsx"), (second, "external-b.xlsx")):
        _write_valid_manifest(
            manifest,
            timestamp="2026-01-01T00:00:00+00:00",
            seed=42,
            config={"N_SIMULATIONS": 1000},
            output_path=external_dir / output,
        )
    stat = first.stat()
    os.utime(second, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    previous_link = external_dir / "previous.json"
    previous_link.symlink_to(first)
    current["previous_run"] = str(previous_link)
    app = AppTest.from_function(
        _compare_with_app,
        args=(
            _load_results_module()["_render_compare_with_selector"],
            str(fixture["current_output"]),
            current,
            current_path,
        ),
    ).run()
    assert not app.exception
    assert app.text[0].value == str(first)

    discovered = str(fixture["prior_b_manifest"].resolve())
    if selected_discovered:
        app.selectbox[0].set_value(discovered).run()
        assert not app.exception
        assert app.text[0].value == discovered

    previous_link.unlink()
    previous_link.symlink_to(second)
    app.run()

    assert not app.exception
    expected_selection = discovered if selected_discovered else str(second)
    assert app.selectbox[0].value == expected_selection
    assert app.text[0].value == expected_selection
    assert "2026-01-01 00:00 UTC — external-a.xlsx" not in app.selectbox[0].options
    assert "2026-01-01 00:00 UTC — external-b.xlsx" in app.selectbox[0].options
    next_selection = str(second) if selected_discovered else discovered
    app.selectbox[0].set_value(next_selection).run()
    assert not app.exception
    assert app.text[0].value == next_selection


@pytest.mark.parametrize("current_at_root", [False, True], ids=["sibling", "nested"])
def test_compare_with_keeps_selected_run_when_discovery_changes_its_label(
    tmp_path: Path, current_at_root: bool
) -> None:
    from streamlit.testing.v1 import AppTest

    module = _load_results_module()
    fixture = _comparison_fixture(tmp_path, current_at_root=current_at_root)
    current_manifest_path = fixture["current_manifest"]
    current_manifest = json.loads(current_manifest_path.read_text())
    selected_manifest = fixture["prior_b_manifest"].resolve()

    app = AppTest.from_function(
        _compare_with_app,
        args=(
            module["_render_compare_with_selector"],
            str(fixture["current_output"]),
            current_manifest,
            current_manifest_path,
        ),
    ).run()
    assert not app.exception
    assert app.text[0].value == str(fixture["prior_a_manifest"].resolve())
    original_label = "2026-01-02 00:00 UTC — prior_b.xlsx"
    assert original_label in app.selectbox[0].options
    app.selectbox[0].set_value(str(selected_manifest)).run()
    assert not app.exception
    assert app.text[0].value == str(selected_manifest)

    new_run_dir = selected_manifest.parent.with_name("prior_c")
    runs_dir = new_run_dir.parent
    runs_stat = runs_dir.stat()
    new_output = new_run_dir / "prior_b.xlsx"
    _write_valid_manifest(
        new_run_dir / "manifest.json",
        timestamp="2026-01-02T00:00:30+00:00",
        seed=42,
        config={"N_SIMULATIONS": 1000},
        output_path=new_output,
    )
    _write_summary_workbook(new_output, te=0.01)
    os.utime(runs_dir, ns=(runs_stat.st_atime_ns, runs_stat.st_mtime_ns + 1_000_000_000))

    app.run()
    assert not app.exception
    assert original_label not in app.selectbox[0].options
    assert "2026-01-02 00:00:00 UTC — prior_b.xlsx" in app.selectbox[0].options
    assert "2026-01-02 00:00:30 UTC — prior_b.xlsx" in app.selectbox[0].options
    assert app.text[0].value == str(selected_manifest)
    app.selectbox[0].set_value(str(new_run_dir / "manifest.json")).run()
    assert not app.exception
    assert app.text[0].value == str(new_run_dir / "manifest.json")


def test_compare_with_falls_back_to_explicit_previous_run_when_selection_disappears(
    tmp_path: Path,
) -> None:
    from streamlit.testing.v1 import AppTest

    fixture = _comparison_fixture(tmp_path)
    current_manifest_path = fixture["current_manifest"]
    current_manifest = json.loads(current_manifest_path.read_text())
    selected_manifest = fixture["prior_b_manifest"].resolve()
    explicit_manifest = fixture["prior_a_manifest"].resolve()

    app = AppTest.from_function(
        _compare_with_app,
        args=(
            _load_results_module()["_render_compare_with_selector"],
            str(fixture["current_output"]),
            current_manifest,
            current_manifest_path,
        ),
    ).run()
    assert not app.exception
    assert app.text[0].value == str(explicit_manifest)
    app.selectbox[0].set_value(str(selected_manifest)).run()
    assert not app.exception
    assert app.text[0].value == str(selected_manifest)

    selected_manifest.parent.rename(selected_manifest.parent.with_name(".archived_prior_b"))
    app.run()

    assert not app.exception
    assert app.selectbox[0].options == ["None", "2026-01-01 00:00 UTC — prior_a.xlsx"]
    assert app.selectbox[0].value == str(explicit_manifest)
    assert app.text[0].value == str(explicit_manifest)


def _same_minute_prior_fixture(
    tmp_path: Path,
    *,
    prior_specs: tuple[tuple[str, str], ...],
    current_timestamp: str,
) -> dict[str, object]:
    runs_root = tmp_path / "runs"
    current_dir = runs_root / "current"
    current_dir.mkdir(parents=True)

    shared_name = "shared_output.xlsx"
    prior_manifests: list[Path] = []
    for directory_name, timestamp in prior_specs:
        prior_dir = runs_root / directory_name
        prior_dir.mkdir(parents=True)
        prior_output = prior_dir / shared_name
        _write_summary_workbook(prior_output, te=0.02)
        prior_manifest = prior_dir / "manifest.json"
        _write_valid_manifest(
            prior_manifest,
            timestamp=timestamp,
            seed=42,
            config={"N_SIMULATIONS": 1000},
            output_path=prior_output,
        )
        prior_manifests.append(prior_manifest)

    current_output = current_dir / "current.xlsx"
    _write_summary_workbook(current_output, te=0.03)
    current_manifest = current_dir / "manifest.json"
    _write_valid_manifest(
        current_manifest,
        timestamp=current_timestamp,
        seed=7,
        config={"N_SIMULATIONS": 1000},
        output_path=current_output,
        previous_run=str(prior_manifests[0]),
    )
    return {
        "current_output": current_output,
        "current_manifest": current_manifest,
        "prior_manifests": prior_manifests,
    }


def _assert_compare_with_label_resolves_manifest(
    module: dict[str, object],
    fixture: dict[str, object],
    manifest_path: Path,
    label: str,
) -> None:
    render_selector = module["_render_compare_with_selector"]
    current_output = fixture["current_output"]
    current_manifest_path = fixture["current_manifest"]
    current_manifest = json.loads(current_manifest_path.read_text())

    fake_st = _ResultsStreamlit()
    session_key = module["_compare_with_session_key"](str(current_output))
    fake_st.session_state[session_key] = label
    render_selector.__globals__["st"] = fake_st

    chosen = render_selector(
        xlsx=str(current_output),
        manifest_data=current_manifest,
        current_manifest_path=current_manifest_path,
    )
    assert chosen == manifest_path.resolve()


def test_compare_with_display_labels_disambiguate_same_parent_name_under_different_ancestors(
    tmp_path: Path,
) -> None:
    module = _load_results_module()
    uniquify = module["_earlier_run_options_with_unique_labels"]
    display_labels = module["_compare_with_display_labels"]
    shared_label = "2026-01-01 12:00 UTC — results.xlsx"
    instant = module["_manifest_instant"](
        {"timestamp": "2026-01-01T12:00:05+00:00"}, tmp_path / "manifest.json"
    )
    options = uniquify(
        [
            module["_EarlierRunOption"](
                manifest_path=tmp_path / batch / "run" / "manifest.json",
                label=shared_label,
                sort_instant=instant,
            )
            for batch in ("batch_a", "batch_b")
        ]
    )
    labels = display_labels(options)
    assert len(set(labels.values())) == 2
    assert "batch_a" in labels[str(options[0].manifest_path)]
    assert "batch_b" in labels[str(options[1].manifest_path)]


def test_discover_earlier_run_options_keeps_two_levels_below_current_directory(
    tmp_path: Path,
) -> None:
    module = _load_results_module()
    discover = module["_discover_earlier_run_options"]
    project_dir = tmp_path / "workspace" / "project"
    nested_dir = project_dir / "runs" / "older"
    nested_dir.mkdir(parents=True)
    nested_out = nested_dir / "older.xlsx"
    _write_summary_workbook(nested_out, te=0.01)
    _write_valid_manifest(
        nested_dir / "manifest.json",
        timestamp="2026-01-01T00:00:00+00:00",
        seed=1,
        config={"N_SIMULATIONS": 100},
        output_path=nested_out,
    )
    current_out = project_dir / "current.xlsx"
    _write_summary_workbook(current_out, te=0.02)
    current_manifest = project_dir / "manifest.json"
    _write_valid_manifest(
        current_manifest,
        timestamp="2026-01-02T00:00:00+00:00",
        seed=2,
        config={"N_SIMULATIONS": 200},
        output_path=current_out,
    )
    options = discover(current_manifest, json.loads(current_manifest.read_text()))
    assert [opt.manifest_path for opt in options] == [(nested_dir / "manifest.json").resolve()]


def test_load_readable_manifest_skips_invalid_utf8(tmp_path: Path) -> None:
    module = _load_results_module()
    load_manifest = module["_load_readable_manifest"]
    bad = tmp_path / "manifest.json"
    bad.write_bytes(b"\xff\xfe not utf-8")
    assert load_manifest(bad) is None


def test_discover_earlier_run_options_sorts_mixed_naive_and_aware_timestamps(
    tmp_path: Path,
) -> None:
    module = _load_results_module()
    discover = module["_discover_earlier_run_options"]
    current_dir = tmp_path / "current"
    prior_a_dir = tmp_path / "prior_naive"
    prior_b_dir = tmp_path / "prior_aware"
    for directory in (current_dir, prior_a_dir, prior_b_dir):
        directory.mkdir(parents=True)

    shared_output_name = "run.xlsx"
    for directory, timestamp in (
        (prior_a_dir, "2026-01-01T10:00:00"),
        (prior_b_dir, "2026-01-01T11:00:00+00:00"),
    ):
        out = directory / shared_output_name
        _write_summary_workbook(out, te=0.01)
        _write_valid_manifest(
            directory / "manifest.json",
            timestamp=timestamp,
            seed=1,
            config={"N_SIMULATIONS": 100},
            output_path=out,
        )

    current_out = current_dir / "current.xlsx"
    _write_summary_workbook(current_out, te=0.02)
    current_manifest = current_dir / "manifest.json"
    _write_valid_manifest(
        current_manifest,
        timestamp="2026-01-02T00:00:00+00:00",
        seed=2,
        config={"N_SIMULATIONS": 200},
        output_path=current_out,
    )
    current_payload = json.loads(current_manifest.read_text())

    options = discover(current_manifest, current_payload)
    assert len(options) == 2
    assert options[0].sort_instant.tzinfo is not None
    assert options[1].sort_instant.tzinfo is not None
    assert options[0].sort_instant > options[1].sort_instant


def test_render_compare_with_selector_resolves_duplicate_labels_by_path(tmp_path: Path) -> None:
    module = _load_results_module()
    render_selector = module["_render_compare_with_selector"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest_path = fixture["current_manifest"]
    current_manifest = json.loads(current_manifest_path.read_text())
    prior_a_manifest = fixture["prior_a_manifest"]
    prior_b_manifest = fixture["prior_b_manifest"]

    dup_instant = "2026-01-01T12:00:00+00:00"
    for manifest_path in (prior_a_manifest, prior_b_manifest):
        payload = json.loads(manifest_path.read_text())
        payload["timestamp"] = dup_instant
        prior_a_output = prior_a_manifest.parent / "shared_name.xlsx"
        prior_b_output = prior_b_manifest.parent / "shared_name.xlsx"
        if manifest_path == prior_a_manifest:
            _write_summary_workbook(prior_a_output, te=0.02)
            payload["cli_args"]["output"] = str(prior_a_output)
            payload["artifact_paths"] = {"output": prior_a_output.name}
        else:
            _write_summary_workbook(prior_b_output, te=0.05)
            payload["cli_args"]["output"] = str(prior_b_output)
            payload["artifact_paths"] = {"output": prior_b_output.name}
        manifest_path.write_text(json.dumps(payload))

    fake_st = _ResultsStreamlit()
    session_key = module["_compare_with_session_key"](str(current_output))
    fake_st.session_state[session_key] = str(prior_b_manifest.resolve())
    render_selector.__globals__["st"] = fake_st

    chosen = render_selector(
        xlsx=str(current_output),
        manifest_data=current_manifest,
        current_manifest_path=current_manifest_path,
    )
    assert chosen == prior_b_manifest.resolve()


def test_earlier_run_options_with_unique_labels_disambiguates_collisions() -> None:
    """Colliding Compare-with labels gain seconds, then run-folder names when needed."""
    from datetime import datetime, timezone

    module = _load_results_module()
    uniquify = module["_earlier_run_options_with_unique_labels"]
    earlier_option = module["_EarlierRunOption"]

    shared_minute_label = "2026-01-01 12:00 UTC — shared_output.xlsx"
    early_instant = datetime(2026, 1, 1, 12, 0, 5, tzinfo=timezone.utc)
    late_instant = datetime(2026, 1, 1, 12, 0, 40, tzinfo=timezone.utc)
    solo_label = "2026-01-02 00:00 UTC — solo_output.xlsx"
    solo_instant = datetime(2026, 1, 2, 0, 0, 0, tzinfo=timezone.utc)
    same_second = datetime(2026, 1, 1, 12, 2, 5, tzinfo=timezone.utc)
    same_second_label = "2026-01-01 12:02 UTC — shared_output.xlsx"

    options = [
        earlier_option(
            Path("/tmp/runs/prior_early/manifest.json"),
            shared_minute_label,
            early_instant,
        ),
        earlier_option(
            Path("/tmp/runs/prior_late/manifest.json"),
            shared_minute_label,
            late_instant,
        ),
        earlier_option(Path("/tmp/runs/solo/manifest.json"), solo_label, solo_instant),
        earlier_option(
            Path("/tmp/runs/same_second_a/manifest.json"),
            same_second_label,
            same_second,
        ),
        earlier_option(
            Path("/tmp/runs/same_second_b/manifest.json"),
            same_second_label,
            same_second,
        ),
    ]
    display = uniquify(options)
    labels = [option.label for option in display]

    assert len(labels) == len(set(labels))
    assert labels[2] == solo_label
    assert "12:00:05" in labels[0]
    assert "12:00:40" in labels[1]
    assert "same_second_a" in labels[3]
    assert "same_second_b" in labels[4]


def test_earlier_run_labels_already_unique_stay_unchanged(tmp_path: Path) -> None:
    """Minute-precision labels are kept when no other option shares the same name."""
    module = _load_results_module()
    earlier_label = module["_earlier_run_label"]
    uniquify = module["_earlier_run_options_with_unique_labels"]
    discover = module["_discover_earlier_run_options"]

    fixture = _comparison_fixture(tmp_path)
    current_manifest_path = fixture["current_manifest"]
    payload = json.loads(current_manifest_path.read_text())
    options = discover(current_manifest_path, payload)
    display = uniquify(options)

    for option in display:
        manifest = json.loads(option.manifest_path.read_text())
        assert option.label == earlier_label(manifest, option.manifest_path)

    mixed_fixture = _same_minute_prior_fixture(
        tmp_path / "mixed",
        prior_specs=(
            ("dup_a", "2026-01-01T12:00:05+00:00"),
            ("dup_b", "2026-01-01T12:00:40+00:00"),
            ("solo", "2026-01-02T00:00:00+00:00"),
        ),
        current_timestamp="2026-01-03T00:00:00+00:00",
    )
    solo_manifest_path = mixed_fixture["prior_manifests"][2]
    mixed_current = mixed_fixture["current_manifest"]
    mixed_payload = json.loads(mixed_current.read_text())
    mixed_display = {
        opt.manifest_path.resolve(): opt for opt in uniquify(discover(mixed_current, mixed_payload))
    }
    solo_manifest = json.loads(solo_manifest_path.read_text())
    solo_resolved = solo_manifest_path.resolve()
    assert mixed_display[solo_resolved].label == earlier_label(solo_manifest, solo_resolved)


def test_render_compare_with_selector_shows_unique_labels_for_same_minute_runs(
    tmp_path: Path,
) -> None:
    """The selectbox must list disambiguated labels, not minute-collapsed duplicates."""
    module = _load_results_module()
    render_selector = module["_render_compare_with_selector"]
    fixture = _same_minute_prior_fixture(
        tmp_path,
        prior_specs=(
            ("prior_early", "2026-01-01T12:00:05+00:00"),
            ("prior_late", "2026-01-01T12:00:40+00:00"),
        ),
        current_timestamp="2026-01-01T12:01:00+00:00",
    )
    current_output = fixture["current_output"]
    current_manifest_path = fixture["current_manifest"]
    current_manifest = json.loads(current_manifest_path.read_text())

    fake_st = _ResultsStreamlit()
    render_selector.__globals__["st"] = fake_st
    render_selector(
        xlsx=str(current_output),
        manifest_data=current_manifest,
        current_manifest_path=current_manifest_path,
    )

    compare_boxes = [entry for entry in fake_st.selectboxes if entry[0] == "Compare with"]
    assert len(compare_boxes) == 1
    labels = compare_boxes[0][1]
    assert labels[0] == "None"
    assert len(labels) == 3
    assert len(set(labels)) == len(labels)
    value_entry = next(
        entry for entry in fake_st.selectbox_value_keys if entry[0] == "Compare with"
    )
    assert value_entry[1][0] == "None"
    assert all(Path(value).name == "manifest.json" for value in value_entry[1][1:])
    assert len(value_entry[1]) == 3


def test_earlier_runs_in_the_same_minute_stay_selectable(tmp_path: Path) -> None:
    """Same-minute priors stay individually selectable via disambiguated Compare with labels.

    Deliberate-break check (#2678): returning discovered options without
    ``_earlier_run_options_with_unique_labels`` makes this test fail on
    ``len(set(minute_labels.values())) == 2`` until disambiguation is restored.
    """
    module = _load_results_module()
    discover = module["_discover_earlier_run_options"]

    minute_apart_fixture = _same_minute_prior_fixture(
        tmp_path / "minute_apart",
        prior_specs=(
            ("prior_early", "2026-01-01T12:00:05+00:00"),
            ("prior_late", "2026-01-01T12:00:40+00:00"),
        ),
        current_timestamp="2026-01-01T12:01:00+00:00",
    )
    minute_current_manifest = minute_apart_fixture["current_manifest"]
    minute_payload = json.loads(minute_current_manifest.read_text())
    minute_options = discover(minute_current_manifest, minute_payload)
    minute_labels = {option.manifest_path.resolve(): option.label for option in minute_options}
    assert len(set(minute_labels.values())) == 2
    for prior_manifest in minute_apart_fixture["prior_manifests"]:
        _assert_compare_with_label_resolves_manifest(
            module,
            minute_apart_fixture,
            prior_manifest,
            minute_labels[prior_manifest.resolve()],
        )

    same_second_fixture = _same_minute_prior_fixture(
        tmp_path / "same_second",
        prior_specs=(
            ("same_second_a", "2026-01-01T12:02:05+00:00"),
            ("same_second_b", "2026-01-01T12:02:05+00:00"),
        ),
        current_timestamp="2026-01-01T12:03:00+00:00",
    )
    second_current_manifest = same_second_fixture["current_manifest"]
    second_payload = json.loads(second_current_manifest.read_text())
    second_options = discover(second_current_manifest, second_payload)
    second_labels = {option.manifest_path.resolve(): option.label for option in second_options}
    assert len(set(second_labels.values())) == 2
    assert "same_second_a" in second_labels[same_second_fixture["prior_manifests"][0].resolve()]
    assert "same_second_b" in second_labels[same_second_fixture["prior_manifests"][1].resolve()]
    for prior_manifest in same_second_fixture["prior_manifests"]:
        _assert_compare_with_label_resolves_manifest(
            module,
            same_second_fixture,
            prior_manifest,
            second_labels[prior_manifest.resolve()],
        )


def test_discovered_and_explicit_previous_run_manifest_both_selectable(tmp_path: Path) -> None:
    """A discovered ``manifest.json`` and a same-area ``previous_run`` file stay distinct."""
    module = _load_results_module()
    discover = module["_discover_earlier_run_options"]
    render_selector = module["_render_compare_with_selector"]
    display_labels = module["_compare_with_display_labels"]

    project_dir = tmp_path / "project"
    discovered_dir = project_dir / "older_run"
    discovered_dir.mkdir(parents=True)
    discovered_out = discovered_dir / "older.xlsx"
    _write_summary_workbook(discovered_out, te=0.01)
    discovered_manifest = discovered_dir / "manifest.json"
    _write_valid_manifest(
        discovered_manifest,
        timestamp="2026-01-01T00:00:00+00:00",
        seed=1,
        config={"N_SIMULATIONS": 100},
        output_path=discovered_out,
    )

    explicit_manifest = project_dir / "previous_run_manifest.json"
    explicit_out = project_dir / "explicit.xlsx"
    _write_summary_workbook(explicit_out, te=0.02)
    _write_valid_manifest(
        explicit_manifest,
        timestamp="2026-01-01T12:00:00+00:00",
        seed=2,
        config={"N_SIMULATIONS": 150},
        output_path=explicit_out,
    )

    current_out = project_dir / "current.xlsx"
    _write_summary_workbook(current_out, te=0.03)
    current_manifest = project_dir / "manifest.json"
    _write_valid_manifest(
        current_manifest,
        timestamp="2026-01-02T00:00:00+00:00",
        seed=3,
        config={"N_SIMULATIONS": 200},
        output_path=current_out,
        previous_run=str(explicit_manifest),
    )
    payload = json.loads(current_manifest.read_text())

    options = discover(current_manifest, payload)
    assert {opt.manifest_path.resolve() for opt in options} == {
        discovered_manifest.resolve(),
        explicit_manifest.resolve(),
    }

    fake_st = _ResultsStreamlit()
    render_selector.__globals__["st"] = fake_st
    render_selector(
        xlsx=str(current_out),
        manifest_data=payload,
        current_manifest_path=current_manifest,
    )
    value_entry = next(
        entry for entry in fake_st.selectbox_value_keys if entry[0] == "Compare with"
    )
    path_values = value_entry[1]
    assert path_values[0] == "None"
    assert {Path(value).resolve() for value in path_values[1:]} == {
        discovered_manifest.resolve(),
        explicit_manifest.resolve(),
    }

    for manifest_path in (discovered_manifest, explicit_manifest):
        session_key = module["_compare_with_session_key"](str(current_out))
        fake_st = _ResultsStreamlit()
        fake_st.session_state[session_key] = str(manifest_path.resolve())
        render_selector.__globals__["st"] = fake_st
        chosen = render_selector(
            xlsx=str(current_out),
            manifest_data=payload,
            current_manifest_path=current_manifest,
        )
        assert chosen == manifest_path.resolve()

    label_map = display_labels(options)
    for manifest_path in (discovered_manifest, explicit_manifest):
        resolved = manifest_path.resolve()
        _assert_compare_with_label_resolves_manifest(
            module,
            {
                "current_output": current_out,
                "current_manifest": current_manifest,
            },
            resolved,
            label_map[str(resolved)],
        )


def test_compare_with_preserves_explicit_previous_run_with_matching_timestamp(
    tmp_path: Path,
) -> None:
    from streamlit.testing.v1 import AppTest

    fixture = _comparison_fixture(tmp_path)
    current_path = fixture["current_manifest"]
    current = json.loads(current_path.read_text())
    explicit_path = fixture["prior_a_manifest"]
    explicit = json.loads(explicit_path.read_text())
    explicit["timestamp"] = current["timestamp"]
    explicit_path.write_text(json.dumps(explicit))

    app = AppTest.from_function(
        _compare_with_app,
        args=(
            _load_results_module()["_render_compare_with_selector"],
            str(fixture["current_output"]),
            current,
            current_path,
        ),
    ).run()

    assert not app.exception
    assert app.text[0].value == str(explicit_path.resolve())
    assert len(app.selectbox[0].options) == 3
    discovered_path = str(fixture["prior_b_manifest"].resolve())
    app.selectbox[0].set_value(discovered_path).run()
    assert not app.exception
    assert app.text[0].value == discovered_path


def test_compare_with_lists_an_explicit_alias_to_a_discovered_run_once(tmp_path: Path) -> None:
    from streamlit.testing.v1 import AppTest

    timestamp = "2026-01-01T12:00:05+00:00"
    fixture = _same_minute_prior_fixture(
        tmp_path,
        prior_specs=(("explicit", timestamp), ("discovered", timestamp)),
        current_timestamp="2026-01-01T12:01:00+00:00",
    )
    explicit_manifest, discovered_manifest = fixture["prior_manifests"]
    previous_alias = tmp_path / "previous.json"
    previous_alias.symlink_to(explicit_manifest)
    current_path = fixture["current_manifest"]
    current = json.loads(current_path.read_text())
    current["previous_run"] = str(previous_alias)

    app = AppTest.from_function(
        _compare_with_app,
        args=(
            _load_results_module()["_render_compare_with_selector"],
            str(fixture["current_output"]),
            current,
            current_path,
        ),
    ).run()

    assert not app.exception
    assert set(app.selectbox[0].options) == {
        "None",
        "2026-01-01 12:00:05 UTC — shared_output.xlsx (explicit)",
        "2026-01-01 12:00:05 UTC — shared_output.xlsx (discovered)",
    }
    assert len(app.selectbox[0].options) == 3
    assert app.text[0].value == str(explicit_manifest.resolve())
    app.selectbox[0].set_value(str(discovered_manifest.resolve())).run()
    assert not app.exception
    assert app.text[0].value == str(discovered_manifest.resolve())


def test_compare_with_selects_explicit_and_discovered_manifests_with_colliding_labels(
    tmp_path: Path,
) -> None:
    from streamlit.testing.v1 import AppTest

    timestamp = "2026-01-01T12:00:05+00:00"
    fixture = _same_minute_prior_fixture(
        tmp_path,
        prior_specs=(("explicit", timestamp), ("discovered", timestamp)),
        current_timestamp="2026-01-01T12:01:00+00:00",
    )
    explicit_manifest, discovered_manifest = fixture["prior_manifests"]
    explicit_manifest = explicit_manifest.rename(
        discovered_manifest.with_name("previous_run_manifest.json")
    )
    explicit_payload = json.loads(explicit_manifest.read_text())
    explicit_payload["artifact_paths"]["output"] = explicit_payload["cli_args"]["output"]
    explicit_manifest.write_text(json.dumps(explicit_payload))
    _write_summary_workbook(Path(explicit_payload["cli_args"]["output"]), te=0.01)
    current_manifest_path = fixture["current_manifest"]
    current_manifest = json.loads(current_manifest_path.read_text())
    current_manifest["previous_run"] = str(explicit_manifest)

    module = _load_results_module()
    app = AppTest.from_function(
        _compare_with_app,
        args=(
            module["_render_compare_with_selector"],
            str(fixture["current_output"]),
            current_manifest,
            current_manifest_path,
        ),
    ).run()

    assert not app.exception
    assert app.text[0].value == str(explicit_manifest)
    labels = app.selectbox[0].options
    assert len(labels) == len(set(labels)) == 3
    for manifest, expected_te in ((discovered_manifest, 0.02), (explicit_manifest, 0.01)):
        app.selectbox[0].set_value(str(manifest)).run()
        assert not app.exception
        assert app.text[0].value == str(manifest)
        chosen = module["_resolve_chosen_prior_run"](Path(app.text[0].value))
        assert chosen.summary is not None
        assert chosen.summary["monthly_TE"].tolist() == [expected_te]
