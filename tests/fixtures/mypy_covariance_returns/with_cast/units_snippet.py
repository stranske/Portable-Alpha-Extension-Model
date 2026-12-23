"""Minimal monthly covariance scale with cast (sync-core regression positive)."""

from __future__ import annotations

from typing import cast

import numpy as np

MONTHS_PER_YEAR = 12


def convert_covariance_monthly_scale(cov: object) -> np.ndarray:
    return cast(np.ndarray, np.asarray(cov, dtype=float) * MONTHS_PER_YEAR)
