"""Minimal monthly covariance scale without cast (sync-core regression negative)."""

from __future__ import annotations

import numpy as np

MONTHS_PER_YEAR = 12


def convert_covariance_monthly_scale(cov: object) -> np.ndarray:
    return np.asarray(cov, dtype=float) * MONTHS_PER_YEAR
