from __future__ import annotations

import hashlib
import json
import subprocess
import warnings as _warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import yaml

if TYPE_CHECKING:
    import pandas as pd

#: Emitted (and recorded in the manifest) when a run has no explicit seed.
SEED_REPRODUCIBILITY_WARNING = (
    "Run executed without an explicit --seed (seed=None): results use a "
    "non-deterministic RNG and cannot be reproduced. Pass --seed to make the "
    "run reproducible."
)


@dataclass
class Manifest:
    git_commit: str
    timestamp: str
    seed: int | None
    substream_ids: Mapping[str, str] | None
    config: Mapping[str, Any]
    data_files: Mapping[str, str]
    cli_args: Mapping[str, Any]
    config_hash: str | None = None
    backend: str | None = None
    run_log: str | None = None
    previous_run: str | None = None
    run_timing: Mapping[str, Any] | None = None
    warnings: Sequence[Mapping[str, Any]] | None = None
    cost: Mapping[str, Any] | None = None
    data_quality: Mapping[str, Any] | None = None
    artifact_paths: Mapping[str, str] | None = None


class ManifestWriter:
    """Write a reproducibility manifest for simulation runs."""

    def __init__(self, path: str | Path = "manifest.json") -> None:
        self.path = Path(path)

    def _manifest_relative_path(self, target: str | Path) -> str:
        target_path = Path(target).expanduser()
        manifest_dir = self.path.expanduser().parent
        try:
            return str(target_path.relative_to(manifest_dir))
        except ValueError:
            try:
                return str(target_path.resolve().relative_to(manifest_dir.resolve()))
            except (OSError, ValueError):
                return str(target_path)

    @staticmethod
    def _hash_file(path: str | Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            h.update(fh.read())
        return h.hexdigest()

    @staticmethod
    def _hash_bytes(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def write(
        self,
        *,
        config_path: str | Path,
        config_snapshot: str | None = None,
        config_snapshot_bytes: bytes | None = None,
        data_files: Sequence[str | Path],
        seed: int | None,
        substream_ids: Mapping[str, str] | None = None,
        cli_args: Mapping[str, Any],
        backend: str | None = None,
        run_log: str | Path | None = None,
        previous_run: str | Path | None = None,
        run_timing: Mapping[str, Any] | None = None,
        warnings: Sequence[Mapping[str, Any]] | None = None,
        cost: Mapping[str, Any] | None = None,
        data_quality: Mapping[str, Any] | None = None,
        artifact_paths: Mapping[str, str | Path] | None = None,
    ) -> None:
        """Write manifest to ``self.path``.

        ``warnings``, ``cost``, and ``data_quality`` are additive optional
        fields (see ``MANIFEST_OPTIONAL_FIELDS``); they default to ``None`` so
        existing callers are unaffected and may be finalized post-run by the CLI.
        """

        repo_root = Path(__file__).resolve().parents[1]
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError, OSError):
            commit = "unknown"
        if config_snapshot is not None:
            cfg_text = config_snapshot
            cfg_bytes = (
                config_snapshot_bytes
                if config_snapshot_bytes is not None
                else config_snapshot.encode()
            )
        else:
            cfg_bytes = Path(config_path).read_bytes()
            cfg_text = cfg_bytes.decode()
        cfg = yaml.safe_load(cfg_text)
        config_hash = self._hash_bytes(cfg_bytes)
        hashes = {str(Path(p)): self._hash_file(p) for p in data_files if Path(p).exists()}
        timing = dict(run_timing) if run_timing else None
        if seed is None:
            with _warnings.catch_warnings():
                _warnings.simplefilter("always", UserWarning)
                _warnings.warn(SEED_REPRODUCIBILITY_WARNING, UserWarning, stacklevel=2)
        normalized_artifacts = (
            {
                str(key): self._manifest_relative_path(value)
                for key, value in artifact_paths.items()
                if value is not None
            }
            if artifact_paths is not None
            else None
        )
        manifest = Manifest(
            git_commit=commit,
            timestamp=datetime.now(timezone.utc).isoformat(),
            seed=seed,
            substream_ids=dict(substream_ids) if substream_ids is not None else None,
            config=cfg,
            data_files=hashes,
            cli_args=dict(cli_args),
            config_hash=config_hash,
            backend=backend,
            run_log=str(run_log) if run_log else None,
            previous_run=str(previous_run) if previous_run else None,
            run_timing=timing,
            warnings=[dict(w) for w in warnings] if warnings is not None else None,
            cost=dict(cost) if cost is not None else None,
            data_quality=dict(data_quality) if data_quality is not None else None,
            artifact_paths=normalized_artifacts,
        )
        self.path.write_text(json.dumps(asdict(manifest), indent=2))


def resolve_manifest_output_path(
    manifest_data: Mapping[str, Any] | None,
    *,
    manifest_path: str | Path | None = None,
) -> Path | None:
    """Resolve the output workbook path referenced by a run manifest.

    Uses ``artifact_paths.output`` first and falls back to legacy
    ``cli_args.output`` only when ``artifact_paths.output`` is missing or blank.
    Whitespace in a nonblank path is preserved. Relative paths are resolved
    against the directory containing ``manifest_path`` when provided.
    For legacy relative paths from ``cli_args.output``, falls back to
    ``manifest_dir / output_path.name`` when the full relative path doesn't exist.
    """
    if not isinstance(manifest_data, Mapping):
        return None
    artifact_paths = manifest_data.get("artifact_paths")
    output = artifact_paths.get("output") if isinstance(artifact_paths, Mapping) else None
    legacy_output = False
    if not isinstance(output, str) or not output.strip():
        cli_args = manifest_data.get("cli_args")
        if not isinstance(cli_args, Mapping):
            return None
        output = cli_args.get("output")
        legacy_output = True
    if not isinstance(output, str) or not output.strip():
        return None

    output_path = Path(output).expanduser()
    if not output_path.is_absolute() and manifest_path is not None:
        manifest_dir = Path(manifest_path).expanduser().parent
        resolved_path = manifest_dir / output_path
        # For legacy relative paths, if the full path doesn't exist, try just the filename
        if legacy_output and not resolved_path.exists():
            resolved_path = manifest_dir / output_path.name
        output_path = resolved_path
    return output_path


def load_manifest_summary(
    manifest_data: Mapping[str, Any] | None,
    *,
    manifest_path: str | Path | None = None,
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame | None, Path | None]:
    """Load the Summary sheet referenced by a run manifest.

    Resolves the workbook path via :func:`resolve_manifest_output_path`. Returns
    ``(None, None)`` when no output path is recorded and ``(None, output_path)``
    when the resolved workbook does not exist or is not a file. Workbook read
    errors (for example ``ImportError``, ``OSError``, ``PermissionError``, and
    ``ValueError``) propagate so callers can decide how to surface or handle
    unreadable workbooks.
    """
    output_path = resolve_manifest_output_path(manifest_data, manifest_path=manifest_path)
    if output_path is None:
        return None, None
    if not output_path.exists() or not output_path.is_file():
        return None, output_path

    import pandas as pd

    from .contracts import SUMMARY_SHEET_NAME

    target_sheet = SUMMARY_SHEET_NAME if sheet_name is None else sheet_name
    frame = pd.read_excel(str(output_path), sheet_name=target_sheet)
    return frame, output_path
