from __future__ import annotations

from .calibration import CalibrationAgent, CalibrationResult
from .importer import DataImportAgent
from .loaders import load_index_returns

__all__ = [
    "DataImportAgent",
    "CalibrationAgent",
    "CalibrationResult",
    "load_fact_set_index_returns",
    "load_index_returns",
]


def __getattr__(name: str) -> object:
    if name == "load_fact_set_index_returns":
        from .fact_set_returns import load_fact_set_index_returns

        return load_fact_set_index_returns
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
