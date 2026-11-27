# -*- coding: utf-8 -*-
"""
metrics.py | Topic 1 (1015_v1) | Discrimination + calibration primitives.

AP is sklearn average_precision_score (NOT trapezoidal PR-AUC) per plan Section 9.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss


def discrimination(y_true, y_score) -> dict:
    y_true = np.asarray(y_true); y_score = np.asarray(y_score)
    out = {"n": int(len(y_true)), "n_pos": int(y_true.sum()),
           "pos_rate": float(y_true.mean()) if len(y_true) else float("nan")}
    if out["n_pos"] == 0 or out["n_pos"] == out["n"]:
        out["auroc"] = float("nan"); out["ap"] = float("nan")
        out["estimable"] = False
        return out
    out["auroc"] = float(roc_auc_score(y_true, y_score))
    out["ap"] = float(average_precision_score(y_true, y_score))  # average precision
    out["estimable"] = True
    return out


def average_precision_from(y_true, y_score) -> float:
    y_true = np.asarray(y_true)
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    return float(average_precision_score(y_true, np.asarray(y_score)))


def brier(y_true, y_score) -> float:
    y_true = np.asarray(y_true)
    if len(y_true) == 0:
        return float("nan")
    return float(brier_score_loss(y_true, np.asarray(y_score)))


def _logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration_in_the_large(y_true, y_score, eps=1e-6) -> float:
    """CITL via offset logistic model: fit intercept only with logit(p) as offset.
    Returns the intercept (0 == perfectly calibrated in the large)."""
    import statsmodels.api as sm
    y = np.asarray(y_true, dtype=float)
    off = _logit(y_score, eps)
    X = np.ones((len(y), 1))
    try:
        res = sm.GLM(y, X, family=sm.families.Binomial(), offset=off).fit()
        return float(res.params[0])
    except Exception:
        return float("nan")


def calibration_slope_intercept(y_true, y_score, eps=1e-6) -> dict:
    """Joint fit logit(y)=a + b*logit(p). slope b, intercept a.
    Perfect calibration: a=0, b=1."""
    import statsmodels.api as sm
    y = np.asarray(y_true, dtype=float)
    lp = _logit(y_score, eps)
    X = sm.add_constant(lp)
    try:
        res = sm.GLM(y, X, family=sm.families.Binomial()).fit()
        return {"intercept": float(res.params[0]), "slope": float(res.params[1]),
                "converged": bool(res.converged)}
    except Exception:
        return {"intercept": float("nan"), "slope": float("nan"), "converged": False}


def calibration_curve_points(y_true, y_score, n_bins=10):
    """Fixed-grid calibration curve: mean predicted vs observed per quantile-free
    equal-width bin over [0,1]. Returns arrays (bin_mid, mean_pred, obs_rate, count)."""
    y_true = np.asarray(y_true, dtype=float); y_score = np.asarray(y_score, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    mids, mp, obs, cnt = [], [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (y_score >= lo) & (y_score < hi if i < n_bins - 1 else y_score <= hi)
        mids.append((lo + hi) / 2)
        if m.sum() > 0:
            mp.append(float(y_score[m].mean())); obs.append(float(y_true[m].mean()))
        else:
            mp.append(float("nan")); obs.append(float("nan"))
        cnt.append(int(m.sum()))
    return np.array(mids), np.array(mp), np.array(obs), np.array(cnt)
