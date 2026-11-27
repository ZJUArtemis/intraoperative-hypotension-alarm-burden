# -*- coding: utf-8 -*-
"""
L4_internal_eval.py | Topic 1 (1015_v1) | Stage L4: internal validation on the
VitalDB held-out TEST split + freeze per-model alarm thresholds.

Produces (local, NOT shipped to MOVER except thresholds.json which travels inside
the models/ bundle):
  outputs/internal/performance_internal.csv      discrimination + calibration (+95% CI)
  outputs/internal/calibration_curve_internal.csv
  outputs/internal/sensitivity_internal.csv       horizon/risk/label grid (primary spec)
  outputs/internal/alarm_internal.csv             alarm metrics at frozen thresholds
  models/thresholds.json                           {model: threshold} frozen on VAL

Thresholds are chosen on the VAL split at the protocol target sensitivity (0.80) and
FROZEN. MOVER applies the identical numeric threshold (plan Section 10, L4).

Usage: python scripts/L4_internal_eval.py
"""
import os, sys, json, logging
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"; DATA = HERE.parent / "data"
MODELS = HERE.parent / "models"
OUT = HERE.parent / "outputs" / "internal"; LOGDIR = HERE.parent / "outputs" / "logs"
for d in (OUT, LOGDIR): d.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))
from common.events import TaskSpec
from common.windows import build_dataset
from common import predictors as P
from common import metrics as M
from common.bootstrap import make_patient_resamples
from common.alarms import simulate_alarms, choose_threshold_for_sensitivity

SEED = 42


def load_minutes_with_split():
    minutes = pd.read_parquet(DATA / "vitaldb_minutes_1015v1.parquet")
    split = pd.read_csv(DATA / "vitaldb_split_1015v1.csv", dtype={"case_id": str})
    minutes["case_id"] = minutes["case_id"].astype(str)
    smap = dict(zip(split.case_id, split.split))
    minutes["split"] = minutes["case_id"].map(smap)
    return minutes


def _ds_for(minutes, which, spec, allow_ffill=False):
    sub = minutes[minutes.split == which]
    return build_dataset(sub, spec, allow_ffill=allow_ffill)


def model_names():
    manifest = json.load(open(MODELS / "model_manifest.json"))
    return list(manifest["models"].keys())


def eval_discrimination_calibration(preds_by_model, y, pids, n_boot):
    """Per-model AUROC/AP/Brier/CITL/slope/intercept with patient-clustered 95% CI."""
    resamples = make_patient_resamples(pids, n_boot=n_boot, seed=SEED)
    rows = []
    for name, p in preds_by_model.items():
        base = M.discrimination(y, p)
        row = {"model": name, "n": base["n"], "n_pos": base["n_pos"],
               "pos_rate": base["pos_rate"], "estimable": base["estimable"]}
        if not base["estimable"]:
            rows.append(row); continue
        row["auroc"] = base["auroc"]; row["ap"] = base["ap"]
        row["brier"] = M.brier(y, p)
        ci = M.calibration_slope_intercept(y, p)
        row["cal_slope"] = ci["slope"]; row["cal_intercept"] = ci["intercept"]
        row["citl"] = M.calibration_in_the_large(y, p)

        # Bootstrap CIs for discrimination metrics only (single pass over replicates;
        # all three metrics computed per resample to avoid 3x the array sorts).
        # Calibration slope/intercept/CITL are reported as point estimates internally;
        # their bootstrap CIs are the EXTERNAL/MOVER contribution (GLM-per-replicate).
        ci = bootstrap_discrim(y, p, resamples)
        for metric in ("auroc", "ap", "brier"):
            row[f"{metric}_lo"] = ci[metric][0]; row[f"{metric}_hi"] = ci[metric][1]
            row[f"{metric}_boot_fail"] = ci["n_fail"]
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_discrim(y, p, resamples, alpha=0.05):
    """Single-pass patient-clustered bootstrap for AUROC/AP/Brier. One sort per
    replicate (not per metric). Returns {metric: (lo, hi)} + n_fail."""
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    au, apv, br = [], [], []
    n_fail = 0
    for idx in resamples:
        yb = y[idx]; pb = p[idx]
        s = yb.sum()
        if s == 0 or s == len(yb):
            n_fail += 1; continue
        try:
            au.append(roc_auc_score(yb, pb))
            apv.append(average_precision_score(yb, pb))
            br.append(brier_score_loss(yb, pb))
        except Exception:
            n_fail += 1
    def q(v):
        return (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) \
            if v else (float("nan"), float("nan"))
    return {"auroc": q(au), "ap": q(apv), "brier": q(br), "n_fail": n_fail}


def _bootstrap(fn, resamples):
    from common.bootstrap import bootstrap_ci
    return bootstrap_ci(fn, resamples)


def freeze_thresholds(minutes, spec, names, target_sens):
    """Choose per-model alarm threshold on VAL at target window-level sensitivity."""
    dsva = _ds_for(minutes, "val", spec)
    thr = {}
    detail = {}
    for name in names:
        b = P.load_bundle(MODELS, name)
        p = P.predict(MODELS, name, b, dsva)
        res = choose_threshold_for_sensitivity(dsva["y"], p, target_sens=target_sens)
        thr[name] = res["threshold"]
        detail[name] = res
    with open(MODELS / "thresholds.json", "w") as f:
        json.dump(thr, f, indent=2)
    with open(OUT / "threshold_selection_val.json", "w") as f:
        json.dump(detail, f, indent=2)
    logging.info(f"froze thresholds (val, target_sens={target_sens}): {thr}")
    return thr


def internal_alarms(minutes, spec, names, thr, silence, mw):
    dste = _ds_for(minutes, "test", spec)
    rows = []
    for name in names:
        b = P.load_bundle(MODELS, name)
        p = P.predict(MODELS, name, b, dste)
        df = pd.DataFrame({"case_id": dste["case_id"], "t": dste["t"], "p": p})
        agg = {"n_decision_points": 0, "n_alarms": 0, "n_valid_alarms": 0,
               "n_extra_alarms": 0, "n_detectable_events": 0, "n_detected_events": 0}
        lead = []
        for cid, g in df.groupby("case_id"):
            es = dste["event_starts"].get(cid, np.array([], dtype=int))
            r = simulate_alarms(g["t"].to_numpy(), g["p"].to_numpy(),
                                np.ones(len(g), bool), es, thr[name],
                                silence=silence, match_window=mw)
            for k in agg: agg[k] += r[k]
            if not np.isnan(r["lead_time_median"]): lead.append(r["lead_time_median"])
        hours = agg["n_decision_points"] / 60.0 if agg["n_decision_points"] else np.nan
        rows.append({"model": name, "threshold": thr[name],
                     "n_decision_points": agg["n_decision_points"], "evaluable_hours": hours,
                     "event_detection_rate": (agg["n_detected_events"] / agg["n_detectable_events"])
                                              if agg["n_detectable_events"] else np.nan,
                     "n_detectable_events": agg["n_detectable_events"],
                     "extra_alarms_per_hour": agg["n_extra_alarms"] / hours if hours else np.nan,
                     "total_alarms_per_hour": agg["n_alarms"] / hours if hours else np.nan,
                     "alarm_ppv": agg["n_valid_alarms"] / agg["n_alarms"] if agg["n_alarms"] else np.nan,
                     "lead_time_median_of_case_medians": float(np.median(lead)) if lead else np.nan})
    return pd.DataFrame(rows)


def sensitivity_grid(minutes, names, proto, n_boot):
    """Internal eval over the frozen sensitivity grid: horizons x risk_map_min x label
    variants (plan Section 5 / protocol.sensitivity_tasks). AUROC+AP only, with CI."""
    st = proto["sensitivity_tasks"]
    rows = []
    for lv in st["label_variants"]:
        for H in st["horizons"]:
            for risk in st["risk_map_min_variants"]:
                spec = TaskSpec(thresh=lv["thresh"], min_len=lv["min_len"],
                                horizon=H, history=proto["task"]["history"],
                                risk_map_min=risk)
                dste = _ds_for(minutes, "test", spec)
                if dste is None:
                    continue
                y = dste["y"]; pids = dste["patient_group_id"]
                resamples = make_patient_resamples(pids, n_boot=n_boot, seed=SEED)
                for name in names:
                    b = P.load_bundle(MODELS, name)
                    p = P.predict(MODELS, name, b, dste)
                    base = M.discrimination(y, p)
                    rec = {"label_variant": lv["name"], "horizon": H, "risk_map_min": risk,
                           "model": name, "n": base["n"], "n_pos": base["n_pos"],
                           "pos_rate": base["pos_rate"], "estimable": base["estimable"]}
                    if base["estimable"]:
                        rec["auroc"] = base["auroc"]; rec["ap"] = base["ap"]
                        ci = bootstrap_discrim(y, p, resamples)
                        rec["auroc_lo"], rec["auroc_hi"] = ci["auroc"]
                        rec["ap_lo"], rec["ap_hi"] = ci["ap"]
                    rows.append(rec)
                logging.info(f"sens grid: {lv['name']} H={H} risk={risk} windows={dste and len(y)}")
    return pd.DataFrame(rows)


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(LOGDIR / f"{ts}_L4_internal.log"),
                                  logging.StreamHandler()])
    proto = yaml.safe_load(open(HERE.parent / "config" / "protocol.yaml"))
    n_boot = int(proto["bootstrap"]["n_boot"])
    target_sens = float(proto["alarms"]["target_sensitivity"])
    silence = proto["alarms"]["silence_min"]; mw = proto["alarms"]["match_window"]

    minutes = load_minutes_with_split()
    names = model_names()
    spec = TaskSpec()  # primary

    # 1) primary internal discrimination + calibration on TEST
    dste = _ds_for(minutes, "test", spec)
    preds = {nm: P.predict(MODELS, nm, P.load_bundle(MODELS, nm), dste) for nm in names}
    perf = eval_discrimination_calibration(preds, dste["y"], dste["patient_group_id"], n_boot)
    perf.to_csv(OUT / "performance_internal.csv", index=False)
    logging.info("wrote performance_internal.csv")

    # calibration curves (primary, per model)
    cc_rows = []
    for nm in names:
        mids, mp, obs, cnt = M.calibration_curve_points(dste["y"], preds[nm], n_bins=10)
        for i in range(len(mids)):
            cc_rows.append({"model": nm, "bin_mid": mids[i], "mean_pred": mp[i],
                            "obs_rate": obs[i], "count": int(cnt[i])})
    pd.DataFrame(cc_rows).to_csv(OUT / "calibration_curve_internal.csv", index=False)

    # 2) freeze alarm thresholds on VAL, evaluate alarms on TEST
    thr = freeze_thresholds(minutes, spec, names, target_sens)
    internal_alarms(minutes, spec, names, thr, silence, mw).to_csv(
        OUT / "alarm_internal.csv", index=False)
    logging.info("wrote alarm_internal.csv + models/thresholds.json")

    # 3) sensitivity grid (27 cells x 4 models). Use the plan's n>=1000 bootstrap floor
    # here rather than the full 2000 reserved for the primary performance table.
    grid_boot = max(1000, int(proto["bootstrap"].get("n_boot_sensitivity", 1000)))
    sensitivity_grid(minutes, names, proto, grid_boot).to_csv(
        OUT / "sensitivity_internal.csv", index=False)
    logging.info("wrote sensitivity_internal.csv")
    logging.info("L4 done")


if __name__ == "__main__":
    main()

