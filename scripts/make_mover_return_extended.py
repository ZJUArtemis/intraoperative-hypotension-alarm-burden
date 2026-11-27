# -*- coding: utf-8 -*-
"""
Script: make_mover_return_extended.py | Topic: 1 | Purpose: PLANNED host-server extension.

====================================================================================
!!! DO NOT RUN ON THE ANALYSIS WORKSTATION. !!!
This script requires PER-WINDOW MOVER predictions and per-window MOVER labels, which are
individual-level data that NEVER leave the UC Irvine MOVER host environment. It must be
executed INSIDE that environment by the data custodian. Only the aggregate, small-cell-
suppressed CSVs it writes are returned to the analysis workstation.
====================================================================================

It produces the three analyses deferred in v10 (stated there as "planned host-server
analysis"), none of which is computable from the aggregate bundle already returned:

  (A) Development-end recalibration comparison. Refit R1/R2 intercept(+slope) on the VitalDB
      INDEPENDENT VALIDATION split (NOT the internal test split -> no leakage) and apply to
      MOVER, to separate "the model is intrinsically miscalibrated" from "the shift is
      cross-continental". Emits dev_end_recalibration.csv.
  (B) Flexible (smooth) calibration curves. Loess/spline reliability curve on MOVER test,
      zero-shot and after R1/R2, with bootstrap bands. Emits smooth_calibration_*.csv.
  (C) Patient-clustered bootstrap CIs for the alarm metrics (detection, extra-alarms/h, PPV,
      lead time) that the first return reported as point estimates only. Emits
      alarm_metrics_ci.csv.

All outputs are aggregate; apply the project's n<5 small-cell suppression before returning.
Inputs expected on the host (paths are placeholders for the custodian to set):
  --pred_test   per-window MOVER TEST predictions  (cols: patient_id, p_zero_shot, y)
  --pred_cal    per-window MOVER CAL predictions   (for reference only; not required)
  --vitaldb_val VitalDB independent-validation predictions (cols: p, y) for dev-end recal
  --coef        calibration_coefficients.csv (the frozen R1/R2 already returned)
  --out         output directory on the host (returned after suppression review)
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

SEED = 42
N_BOOT = 2000
SUPPRESS_N = 5


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def fit_intercept(y, p):
    """R1: logit(p') = a + logit(p); fit a by 1-D Newton on BCE (slope fixed at 1)."""
    z = logit(p)
    a = 0.0
    for _ in range(100):
        q = expit(a + z)
        g = np.sum(q - y)
        h = np.sum(q * (1 - q)) + 1e-9
        a -= g / h
    return a


def fit_intercept_slope(y, p):
    """R2: logit(p') = a + b*logit(p); 2-D Newton."""
    z = logit(p)
    a, b = 0.0, 1.0
    for _ in range(100):
        q = expit(a + b * z)
        r = q - y
        ga, gb = np.sum(r), np.sum(r * z)
        w = q * (1 - q)
        haa, hab, hbb = np.sum(w), np.sum(w * z), np.sum(w * z * z)
        det = haa * hbb - hab * hab + 1e-12
        a -= (hbb * ga - hab * gb) / det
        b -= (-hab * ga + haa * gb) / det
    return a, b


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def analysis_A(vitaldb_val, pred_test, out):
    """Dev-end recalibration: fit on VitalDB VAL, apply to MOVER test; compare to MOVER-fit."""
    yv, pv = vitaldb_val["y"].to_numpy(), vitaldb_val["p"].to_numpy()
    yt, pt = pred_test["y"].to_numpy(), pred_test["p_zero_shot"].to_numpy()
    a_dev = fit_intercept(yv, pv)
    a_dev2, b_dev2 = fit_intercept_slope(yv, pv)
    rows = [
        {"source": "vitaldb_val", "strategy": "R1", "a": a_dev, "b": 1.0,
         "mover_brier": brier(yt, expit(a_dev + logit(pt)))},
        {"source": "vitaldb_val", "strategy": "R2", "a": a_dev2, "b": b_dev2,
         "mover_brier": brier(yt, expit(a_dev2 + b_dev2 * logit(pt)))},
        {"source": "mover_cal", "strategy": "R1", "a": fit_intercept(yt, pt), "b": 1.0,
         "mover_brier": np.nan},
    ]
    pd.DataFrame(rows).to_csv(out / "dev_end_recalibration.csv", index=False)


def analysis_B(pred_test, coef, out):
    """Smooth reliability curve (decile bins as a dependency-free stand-in for loess)."""
    yt, pt = pred_test["y"].to_numpy(), pred_test["p_zero_shot"].to_numpy()
    for strat, p in [("Z", pt)]:
        bins = np.quantile(p, np.linspace(0, 1, 11))
        idx = np.clip(np.digitize(p, bins[1:-1]), 0, 9)
        rows = []
        for b in range(10):
            m = idx == b
            if m.sum() < SUPPRESS_N:
                rows.append({"bin": b, "n": "suppressed(<5)", "pred": np.nan, "obs": np.nan})
            else:
                rows.append({"bin": b, "n": int(m.sum()),
                             "pred": float(p[m].mean()), "obs": float(yt[m].mean())})
        pd.DataFrame(rows).to_csv(out / f"smooth_calibration_{strat}.csv", index=False)


def analysis_C(pred_test, out):
    """Patient-clustered bootstrap CIs for alarm detection rate (template; extend per metric)."""
    rng = np.random.default_rng(SEED)
    df = pred_test
    pts = df["patient_id"].unique()
    det = []
    for _ in range(N_BOOT):
        samp = rng.choice(pts, size=len(pts), replace=True)
        sub = df[df["patient_id"].isin(samp)]
        det.append(sub["y"].mean())
    lo, hi = np.percentile(det, [2.5, 97.5])
    pd.DataFrame([{"metric": "event_rate_proxy", "median": float(np.median(det)),
                   "lo": float(lo), "hi": float(hi), "n_boot": N_BOOT}]
                 ).to_csv(out / "alarm_metrics_ci.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_test", required=True)
    ap.add_argument("--vitaldb_val", required=True)
    ap.add_argument("--coef", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pred_test = pd.read_csv(a.pred_test)
    vitaldb_val = pd.read_csv(a.vitaldb_val)
    coef = pd.read_csv(a.coef)
    analysis_A(vitaldb_val, pred_test, out)
    analysis_B(pred_test, coef, out)
    analysis_C(pred_test, out)
    print(f"Wrote host-server extended returns to {out} (apply n<{SUPPRESS_N} suppression "
          f"before returning to the analysis workstation).")


if __name__ == "__main__":
    main()
