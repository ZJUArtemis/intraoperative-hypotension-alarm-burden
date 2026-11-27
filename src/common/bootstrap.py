# -*- coding: utf-8 -*-
"""
bootstrap.py | Topic 1 (1015_v1) | Patient-clustered bootstrap CIs.

Resamples PATIENTS (with replacement), keeping all windows of each drawn patient.
Shared resample indices are reused across models for paired differences (plan S9).
"""
from __future__ import annotations
import numpy as np


def make_patient_resamples(patient_ids, n_boot=2000, seed=42):
    """Return list of index arrays into the row space, one per bootstrap replicate.
    Each replicate draws patients with replacement and concatenates all their rows."""
    patient_ids = np.asarray(patient_ids)
    uniq = np.unique(patient_ids)
    # precompute row indices per patient
    rows_by_pat = {p: np.where(patient_ids == p)[0] for p in uniq}
    rng = np.random.default_rng(seed)
    resamples = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([rows_by_pat[p] for p in drawn])
        resamples.append(idx)
    return resamples


def bootstrap_ci(values_fn, resamples, alpha=0.05):
    """values_fn(idx)->float applied over each resample; returns (median, lo, hi,
    n_valid, n_fail)."""
    vals = []
    fail = 0
    for idx in resamples:
        try:
            v = values_fn(idx)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                fail += 1; continue
            vals.append(v)
        except Exception:
            fail += 1
    if not vals:
        return float("nan"), float("nan"), float("nan"), 0, fail
    vals = np.asarray(vals)
    return (float(np.median(vals)),
            float(np.quantile(vals, alpha / 2)),
            float(np.quantile(vals, 1 - alpha / 2)),
            int(len(vals)), int(fail))
