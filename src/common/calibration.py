# -*- coding: utf-8 -*-
"""
calibration.py | Topic 1 (1015_v1) | Logistic recalibration (R1 intercept-only,
R2 intercept+slope). Fit on MOVER calibration set, applied to locked test set.

Z  : frozen model (no recalibration).
R1 : logit(p_new) = a + logit(p_orig)           (intercept update)
R2 : logit(p_new) = a + b*logit(p_orig)          (intercept + slope)
"""
from __future__ import annotations
import numpy as np

EPS = 1e-6


def _logit(p, eps=EPS):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fit_recalibration(y_cal, p_cal, mode="R2", l2=0.0):
    """Fit on calibration set. Returns dict with params + status flags.
    Degenerate fits (separation / non-convergence / slope<=0 for R2) are FLAGGED,
    not silently accepted."""
    import statsmodels.api as sm
    y = np.asarray(y_cal, dtype=float)
    lp = _logit(p_cal)
    status = {"mode": mode, "n_cal": int(len(y)), "n_pos": int(y.sum()),
              "converged": False, "degenerate": False, "note": ""}
    if y.sum() == 0 or y.sum() == len(y):
        status["degenerate"] = True; status["note"] = "single-class calibration set"
        return {"a": 0.0, "b": 1.0, "status": status}
    try:
        if mode == "R1":
            X = np.ones((len(y), 1))
            res = sm.GLM(y, X, family=sm.families.Binomial(), offset=lp).fit()
            a, b = float(res.params[0]), 1.0
        elif mode == "R2":
            X = sm.add_constant(lp)
            if l2 > 0:
                res = sm.GLM(y, X, family=sm.families.Binomial()).fit_regularized(
                    alpha=l2, L1_wt=0.0)
                a, b = float(res.params[0]), float(res.params[1])
                res_conv = True
            else:
                res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
                a, b = float(res.params[0]), float(res.params[1])
                res_conv = bool(res.converged)
            status["converged"] = res_conv if mode == "R2" else True
        else:
            raise ValueError(f"unknown mode {mode}")
        if mode == "R1":
            status["converged"] = bool(res.converged)
        if mode == "R2" and b <= 0:
            status["degenerate"] = True
            status["note"] = f"non-positive slope b={b:.3f}"
        return {"a": a, "b": b, "status": status}
    except Exception as e:
        status["note"] = f"fit error: {e}"
        return {"a": 0.0, "b": 1.0, "status": status}


def apply_recalibration(p, params):
    a, b = params["a"], params["b"]
    return _sigmoid(a + b * _logit(p))
