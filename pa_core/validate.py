from __future__ import annotations

import argparse
import sys
import types

from pydantic import ValidationError

from .config import (
    load_config,
    suggest_config_key_corrections,
    unknown_config_keys,
)
from .schema import load_scenario

_yaml: types.ModuleType | None
try:
    import yaml as _yaml
except ImportError:  # pragma: no cover - dependency optional
    _yaml = None
yaml: types.ModuleType | None = _yaml


def _print_config_key_suggestions(
    raw_config: dict[str, object],
    *,
    exc_text: str = "",
) -> None:
    unknown = unknown_config_keys(raw_config)
    for line in suggest_config_key_corrections(unknown):
        if line not in exc_text:
            print(line)


def _exit_if_unknown_config_keys(raw_config: dict[str, object]) -> None:
    """Reject configs whose raw YAML still contains unrecognized top-level keys."""
    if unknown_config_keys(raw_config):
        _print_config_key_suggestions(raw_config)
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate YAML against a schema")
    parser.add_argument(
        "--schema",
        choices=["scenario", "config"],
        default="scenario",
        help="Type of YAML file to validate",
    )
    parser.add_argument("path", help="YAML file")
    args = parser.parse_args(argv)
    raw_config: dict[str, object] | None = None
    if args.schema == "config" and yaml is not None:
        try:
            from pathlib import Path

            loaded = yaml.safe_load(Path(args.path).read_text()) or {}
            if isinstance(loaded, dict):
                raw_config = loaded
        except (FileNotFoundError, PermissionError, yaml.YAMLError):
            raw_config = None
    try:
        if args.schema == "scenario":
            load_scenario(args.path)
        else:
            load_config(args.path)
    except (
        ValidationError,
        ValueError,
    ) as exc:  # pragma: no cover - reached via SystemExit
        print(exc)
        # For config schema, also surface canonical field names to aid users/tests
        if args.schema == "config" and raw_config is not None:
            _print_config_key_suggestions(raw_config, exc_text=str(exc))
            required = ("N_SIMULATIONS", "N_MONTHS")
            missing = [k for k in required if k not in raw_config]
            if missing:
                print("Missing required field(s): " + ", ".join(missing))
        sys.exit(1)
    if args.schema == "config" and raw_config is not None:
        _exit_if_unknown_config_keys(raw_config)
    print("OK")


if __name__ == "__main__":  # pragma: no cover
    main()
