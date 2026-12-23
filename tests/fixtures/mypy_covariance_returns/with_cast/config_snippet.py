"""Minimal annual_cov_to_monthly with cast (sync-core regression positive)."""

from __future__ import annotations

from typing import cast

import numpy as np

MONTHS_PER_YEAR = 12


def annual_cov_to_monthly(cov: np.ndarray) -> np.ndarray:
    return cast(np.ndarray, np.asarray(cov, dtype=float) / MONTHS_PER_YEAR)
