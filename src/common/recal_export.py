# -*- coding: utf-8 -*-
"""Export mapping for zero-shot / R1 / R2 recalibration coefficients.

Historical bspc_host_run.py computed R2 probabilities from the joint (a2, b2)
fit but wrote the R1 intercept `a` into `recal_a` for every strategy, including
Z and R2. Performance rows used the correct probabilities; only the exported
coefficient columns were mis-mapped. Historical Newton a2 was not saved.

This helper is the 2026-11-16 reviewable correction for new exports. It does
not alter historical CSV files.
"""
import math


def recal_export_fields(strategy, a_r1, a2, b2, digits=4):
    """Return recal_a / recal_b for a named strategy.

    Z: no recalibration coefficients (NaN, NaN)
    R1: intercept-only (a_r1, 1.0)
    R2: joint intercept-slope (a2, b2)
    """
    if strategy == "Z":
        return {"recal_a": float("nan"), "recal_b": float("nan")}
    if strategy == "R1":
        return {"recal_a": round(float(a_r1), digits), "recal_b": 1.0}
    if strategy == "R2":
        return {"recal_a": round(float(a2), digits), "recal_b": round(float(b2), digits)}
    raise ValueError(f"unknown recalibration strategy: {strategy}")


def historical_export_fields(strategy, a_r1, a2, b2, digits=4):
    """Reproduce the historical mis-mapping (for tests / audit only)."""
    return {
        "recal_a": round(float(a_r1), digits),
        "recal_b": round(float(b2), digits) if strategy == "R2" else 1.0,
    }


def fields_equal(a, b, tol=1e-12):
    def _eq(x, y):
        if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y):
            return True
        return abs(float(x) - float(y)) <= tol
    return _eq(a["recal_a"], b["recal_a"]) and _eq(a["recal_b"], b["recal_b"])
