# -*- coding: utf-8 -*-
"""
quality.py | Topic 1 (1015_v1) | Range gating + observed-flag construction.

Center-agnostic. Takes raw per-minute MAP/HR arrays (possibly with sentinels /
out-of-range values) and returns cleaned values + observed flags on the SAME grid.
"""
from __future__ import annotations
import numpy as np

# Section 6 initial plausible ranges. Out-of-range -> set to missing (NOT clipped).
MAP_MIN, MAP_MAX = 20.0, 250.0
HR_MIN, HR_MAX = 20.0, 200.0


def gate_signal(values: np.ndarray, lo: float, hi: float):
    """Return (clean_values_with_nan, observed_flag). A value is observed iff it is
    finite and within [lo, hi]. Sentinels (0, negatives) fall out via the range test
    for MAP/HR because lo>=20."""
    v = np.asarray(values, dtype=float).copy()
    obs = np.isfinite(v) & (v >= lo) & (v <= hi)
    v[~obs] = np.nan
    return v, obs.astype(np.int64)


def gate_map(values):
    return gate_signal(values, MAP_MIN, MAP_MAX)


def gate_hr(values):
    return gate_signal(values, HR_MIN, HR_MAX)


def coverage_stats(obs: np.ndarray) -> dict:
    obs = np.asarray(obs)
    n = len(obs)
    return {"n_minutes": int(n),
            "n_observed": int(obs.sum()),
            "frac_observed": float(obs.mean()) if n else float("nan"),
            "frac_missing": float(1 - obs.mean()) if n else float("nan")}
