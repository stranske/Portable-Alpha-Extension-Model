from __future__ import annotations

import json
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
        **_kwargs: object,
    ) -> str:
        chosen = (
            str(self.session_state[key])
            if key is not None and key in self.session_state
            else str(options[index])
        )
        if key is not None:
            self.session_state[key] = chosen
        self.selectboxes.append((label, list(options), chosen))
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
    import dashboard.components.explain_results as explain_module
    import pa_core.llm.result_explain as core_explain
    from test_dashboard_explain_results import FakeStreamlit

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


def _comparison_fixture(tmp_path: Path) -> dict[str, object]:
    runs_root = tmp_path / "runs"
    prior_dir = runs_root / "prior_a"
    alt_dir = runs_root / "prior_b"
    current_dir = runs_root / "current"
    for directory in (prior_dir, alt_dir, current_dir):
        directory.mkdir(parents=True)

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
    session_key = module["_compare_with_session_key"](str(current_output))
    prior_label = module["_earlier_run_label"](
        json.loads(prior_b_manifest.read_text()), prior_b_manifest
    )
    fake_st.session_state[session_key] = prior_label

    packet_kwargs: dict[str, object] = {}

    async def _capture_packet(**kwargs: object) -> tuple[str, str]:
        packet_kwargs.update(kwargs)
        return ("packet.pptx", "packet.xlsx")

    monkeypatch.setattr(export_packet, "create_export_packet_async", _capture_packet)

    def _run_export_button(_st_obj: object, *, factory, **_kwargs: object) -> None:
        asyncio.run(factory())

    render_comparison = module["_render_comparison_panel"]
    captured_panel: dict[str, object] = {}

    def _render_compare_wrapper(**kwargs: object) -> object:
        captured_panel.update(kwargs)
        return render_comparison(
            **{**kwargs, "render_panel": lambda **_panel_kwargs: None},
        )

    main.__globals__.update(
        {
            "st": fake_st,
            "render_settings_sidebar": lambda _default: (str(current_output), "theme.toml"),
            "apply_theme": lambda _theme: None,
            "load_results_workbook": lambda *_args, **_kwargs: (summary, None),
            "manifest_path_for_output": lambda _xlsx: current_manifest,
            "_render_explain_results": lambda **_kwargs: None,
            "_render_comparison_panel": _render_compare_wrapper,
            "PLOTS": {"Headline": "headline"},
            "_get_plot_fn": lambda _name: lambda frame: {"rows": len(frame)},
            "render_png_download": lambda *_args, **_kwargs: None,
            "render_async_export_button": _run_export_button,
        }
    )

    main()

    metric_tables = [frame for frame in fake_st.dataframes if "Metric" in frame.columns]
    assert metric_tables
    assert metric_tables[0].loc[0, "Previous"] == pytest.approx(0.05)
    assert captured_panel["chosen_prior"].manifest_path == prior_b_manifest.resolve()
    assert packet_kwargs["prev_manifest"] == json.loads(prior_b_manifest.read_text())
    assert packet_kwargs["prev_summary_df"] is not None
    assert packet_kwargs["prev_summary_df"]["monthly_TE"].iloc[0] == pytest.approx(0.05)


def test_choosing_another_run_changes_the_table(tmp_path) -> None:
    module = _load_results_module()
    main = module["main"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest = fixture["current_manifest"]
    prior_b_manifest = fixture["prior_b_manifest"]
    summary = fixture["summary"]

    fake_st = _ResultsStreamlit()
    session_key = module["_compare_with_session_key"](str(current_output))
    prior_label = module["_earlier_run_label"](
        json.loads(prior_b_manifest.read_text()), prior_b_manifest
    )
    fake_st.session_state[session_key] = prior_label

    current_output.write_bytes(b"placeholder")

    main.__globals__.update(
        {
            "st": fake_st,
            "render_settings_sidebar": lambda _default: (str(current_output), "theme.toml"),
            "apply_theme": lambda _theme: None,
            "load_results_workbook": lambda *_args, **_kwargs: (summary, None),
            "manifest_path_for_output": lambda _xlsx: current_manifest,
            "_render_explain_results": lambda **_kwargs: None,
            "_render_comparison_panel": lambda **_kwargs: None,
            "PLOTS": {"Headline": "headline"},
            "_get_plot_fn": lambda _name: lambda frame: {"rows": len(frame)},
            "render_png_download": lambda *_args, **_kwargs: None,
            "render_async_export_button": lambda *_args, **_kwargs: None,
        }
    )

    main()

    metric_tables = [frame for frame in fake_st.dataframes if "Metric" in frame.columns]
    assert metric_tables[0].loc[0, "Previous"] == pytest.approx(0.05)


def test_different_seed_is_named(tmp_path) -> None:
    module = _load_results_module()
    main = module["main"]
    fixture = _comparison_fixture(tmp_path)
    current_output = fixture["current_output"]
    current_manifest = fixture["current_manifest"]
    prior_b_manifest = fixture["prior_b_manifest"]
    summary = fixture["summary"]

    fake_st = _ResultsStreamlit()
    session_key = module["_compare_with_session_key"](str(current_output))
    prior_label = module["_earlier_run_label"](
        json.loads(prior_b_manifest.read_text()), prior_b_manifest
    )
    fake_st.session_state[session_key] = prior_label
    current_output.write_bytes(b"placeholder")

    main.__globals__.update(
        {
            "st": fake_st,
            "render_settings_sidebar": lambda _default: (str(current_output), "theme.toml"),
            "apply_theme": lambda _theme: None,
            "load_results_workbook": lambda *_args, **_kwargs: (summary, None),
            "manifest_path_for_output": lambda _xlsx: current_manifest,
            "_render_explain_results": lambda **_kwargs: None,
            "_render_comparison_panel": lambda **_kwargs: None,
            "PLOTS": {"Headline": "headline"},
            "_get_plot_fn": lambda _name: lambda frame: {"rows": len(frame)},
            "render_png_download": lambda *_args, **_kwargs: None,
            "render_async_export_button": lambda *_args, **_kwargs: None,
        }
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
    session_key = module["_compare_with_session_key"](str(current_output))
    prior_label = module["_earlier_run_label"](
        json.loads(prior_a_manifest.read_text()), prior_a_manifest
    )
    fake_st.session_state[session_key] = prior_label
    current_output.write_bytes(b"placeholder")

    main.__globals__.update(
        {
            "st": fake_st,
            "render_settings_sidebar": lambda _default: (str(current_output), "theme.toml"),
            "apply_theme": lambda _theme: None,
            "load_results_workbook": lambda *_args, **_kwargs: (summary, None),
            "manifest_path_for_output": lambda _xlsx: current_manifest,
            "_render_explain_results": lambda **_kwargs: None,
            "_render_comparison_panel": lambda **_kwargs: None,
            "PLOTS": {"Headline": "headline"},
            "_get_plot_fn": lambda _name: lambda frame: {"rows": len(frame)},
            "render_png_download": lambda *_args, **_kwargs: None,
            "render_async_export_button": lambda *_args, **_kwargs: None,
        }
    )

    main()

    assert current_manifest.read_text() == before_current
    assert prior_a_manifest.read_text() == before_prior
