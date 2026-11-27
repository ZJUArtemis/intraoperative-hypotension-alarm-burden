# -*- coding: utf-8 -*-
"""
05_evaluate.py | Topic 1 (1015_v1) | MOVER Stage M4a: discrimination + calibration
with patient-clustered bootstrap CIs, for Z/R1/R2 of every model on the TEST set.

Writes performance.csv, performance_differences.csv, calibration_curve.csv,
roc_pr_points.csv (all returnable summaries). Operates on prediction files only
(reuses frozen predictions; no re-inference).

Usage: python scripts/05_evaluate.py config/paths.yaml
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from common import metrics as M
from common.bootstrap import make_patient_resamples, bootstrap_ci

N_BOOT = 2000


def eval_column(df, ycol, pcol, resamples):
    y = df[ycol].to_numpy(); p = df[pcol].to_numpy()
    base = M.discrimination(y, p)
    if not base["estimable"]:
        return {"estimable": False, "n": base["n"], "n_pos": base["n_pos"]}
    out = {"estimable": True, "n": base["n"], "n_pos": base["n_pos"],
           "pos_rate": base["pos_rate"], "auroc": base["auroc"], "ap": base["ap"],
           "brier": M.brier(y, p)}
    ci = M.calibration_slope_intercept(y, p)
    out["cal_slope"] = ci["slope"]; out["cal_intercept"] = ci["intercept"]
    out["citl"] = M.calibration_in_the_large(y, p)
    # bootstrap CIs
    for metric, fn in (("auroc", lambda idx: M.discrimination(y[idx], p[idx]).get("auroc")),
                       ("ap", lambda idx: M.discrimination(y[idx], p[idx]).get("ap")),
                       ("brier", lambda idx: M.brier(y[idx], p[idx]))):
        med, lo, hi, nv, nf = bootstrap_ci(fn, resamples)
        out[f"{metric}_lo"] = lo; out[f"{metric}_hi"] = hi
    return out


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg.get("output_dir", "outputs"))
    test = pd.read_parquet(out / "predictions_test_recal.parquet")
    # columns are p_<model>_<strat>; model may contain underscores (map_only, trend_lr)
    # so strip the p_ prefix and the known strategy suffix rather than split()[1].
    STRATS = ("Z", "R1", "R2")
    model_names = sorted({c[2:].rsplit("_", 1)[0] for c in test.columns
                          if c.startswith("p_") and c.rsplit("_", 1)[-1] in STRATS})
    resamples = make_patient_resamples(test["patient_group_id"].to_numpy(), N_BOOT, seed=42)

    rows = []
    for name in model_names:
        for strat in ("Z", "R1", "R2"):
            col = f"p_{name}_{strat}"
            if col not in test.columns:
                continue
            r = eval_column(test, "y", col, resamples)
            r.update({"model": name, "strategy": strat}); rows.append(r)
    perf = pd.DataFrame(rows)
    perf.to_csv(out / "performance.csv", index=False)
    print(perf[["model", "strategy", "n", "n_pos", "auroc", "ap", "brier",
                "cal_slope", "cal_intercept"]].to_string())

    # paired model differences (same resample indices), AUROC on Z
    diff_rows = []
    y = test["y"].to_numpy()
    for i, a in enumerate(model_names):
        for b in model_names[i + 1:]:
            ca, cb = f"p_{a}_Z", f"p_{b}_Z"
            if ca not in test or cb not in test:
                continue
            pa, pb = test[ca].to_numpy(), test[cb].to_numpy()
            def dfn(idx):
                da = M.discrimination(y[idx], pa[idx]).get("auroc")
                db = M.discrimination(y[idx], pb[idx]).get("auroc")
                return None if (da is None or db is None) else da - db
            med, lo, hi, nv, nf = bootstrap_ci(dfn, resamples)
            diff_rows.append({"model_a": a, "model_b": b, "metric": "auroc_Z",
                              "diff_median": med, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(diff_rows).to_csv(out / "performance_differences.csv", index=False)

    # calibration curves (fixed grid) for Z/R1/R2 of each model
    cc_rows = []
    for name in model_names:
        for strat in ("Z", "R1", "R2"):
            col = f"p_{name}_{strat}"
            if col not in test.columns:
                continue
            mid, mp, obs, cnt = M.calibration_curve_points(test["y"], test[col], n_bins=10)
            for j in range(len(mid)):
                cc_rows.append({"model": name, "strategy": strat, "bin_mid": mid[j],
                                "mean_pred": mp[j], "obs_rate": obs[j], "count": int(cnt[j])})
    pd.DataFrame(cc_rows).to_csv(out / "calibration_curve.csv", index=False)
    print(f"\nwrote performance.csv, performance_differences.csv, calibration_curve.csv")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 05_evaluate.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
