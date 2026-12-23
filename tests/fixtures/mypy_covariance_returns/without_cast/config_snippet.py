"""Minimal annual_cov_to_monthly without cast (sync-core regression negative)."""

from __future__ import annotations

import numpy as np

MONTHS_PER_YEAR = 12


def annual_cov_to_monthly(cov: np.ndarray) -> np.ndarray:
    return np.asarray(cov, dtype=float) / MONTHS_PER_YEAR
