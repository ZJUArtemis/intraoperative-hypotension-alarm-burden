# -*- coding: utf-8 -*-
"""
v11_host_run.py | Topic 1 (1015_v1) | Self-contained MOVER host driver for the four
prespecified v11 external analyses (Supplementary Methods S7).

====================================================================================
RUN THIS INSIDE THE UC IRVINE MOVER HOST ENVIRONMENT ONLY.
It reads per-window MOVER predictions/labels (individual-level data that never leave
the host) and writes ONLY aggregate, small-cell-suppressed (n<5) CSVs to --out, which
are what you return to the analysis workstation. No individual-level rows are written.
====================================================================================

This driver is correct-by-construction: it reuses the SAME frozen project modules that
produced every other number in the manuscript (src/common/predictors.py for inference,
src/common/alarms.py for the alarm simulation, with per-case event-start minutes handled
exactly as in scripts/L4_internal_eval.py), so the returned numbers are directly
comparable to the internal results.

INPUTS (already present on the host from the earlier validation stages):
  outputs/mover_datasets.pkl   built by scripts/02_build_datasets step; a dict with
                               "cal" and "test" subsets, each a dict of arrays:
                               X_map, X_hr, y, case_id, patient_group_id, t, event_starts
  models/                      frozen WEIGHTED bundles (shipped in the validation bundle)
  models_ablation/             frozen UNWEIGHTED bundles (shipped with THIS package:
                               xgboost_unweighted/, sequence_unweighted/)
  models/thresholds.json       frozen per-model alarm thresholds

USAGE (from the repo root on the host, after `cp config/paths.example.yaml config/paths.yaml`):
  python scripts/v11_host_run.py \
      --datasets outputs/mover_datasets.pkl \
      --models models --models_ablation models_ablation \
      --thresholds models/thresholds.json \
      --out outputs/v11_host_return

Then review outputs/v11_host_return/*.csv for any residual small cells and return them.
"""
import argparse, json, pickle
from pathlib import Path
import numpy as np, pandas as pd

import sys
HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from common import predictors as P
from common.alarms import simulate_alarms, SILENCE_MIN, MATCH_WINDOW

SEED = 42
N_BOOT = 2000
SUPPRESS_N = 5
FA_CAP = 4.0            # prespecified extra-alarms/h cap (fixed before touching locked test)
HORIZON_MIN = 5
DCA_THRESHOLDS = np.round(np.arange(0.01, 0.3001, 0.01), 4)

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def fit_intercept(y, p):
    """R1 intercept-only recalibration: logit(p')=a+logit(p); 1-D Newton on BCE."""
    z = logit(np.asarray(p)); y = np.asarray(y, float); a = 0.0
    for _ in range(100):
        q = expit(a + z); g = np.sum(q - y); h = np.sum(q * (1 - q)) + 1e-9
        a -= g / h
    return float(a)


def predict_all(models_dir, ds, names):
    """Per-window probabilities for every model in `names`, via the frozen code path."""
    out = {}
    for nm in names:
        b = P.load_bundle(models_dir, nm)
        out[nm] = np.asarray(P.predict(models_dir, nm, b, ds), dtype=float)
    return out


def discrim_row(y, p):
    """AUROC + Brier + CITL + Brier skill, matching the project metric definitions."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(y, int); p = np.asarray(p, float)
    prev = float(np.mean(y)); ref = prev * (1 - prev) if 0 < prev < 1 else float("nan")
    br = brier(y, p)
    return {"auroc": round(float(roc_auc_score(y, p)), 4),
            "ap": round(float(average_precision_score(y, p)), 4),
            "brier": round(br, 4), "citl": round(fit_intercept(y, p), 4),
            "mean_pred": round(float(np.mean(p)), 4), "obs_rate": round(prev, 4),
            "brier_skill": round(1 - br / ref, 4) if ref == ref else float("nan")}


# ---- (1) external unweighted ablation -----------------------------------------
def analysis_external_ablation(ds_test, models_dir, models_abl_dir, out):
    """Weighted vs unweighted XGBoost + Transformer on the MOVER locked test set,
    zero-shot (Z) and after intercept recalibration (R1 fitted on the SAME test set
    -- this is the apparent-calibration reference, matching S6 panel (d) framing)."""
    y = ds_test["y"]
    weighted = predict_all(models_dir, ds_test, ["xgboost", "sequence"])
    unweighted = {}
    for nm, sub in [("xgboost", "xgboost_unweighted"), ("sequence", "sequence_unweighted")]:
        b = P.load_bundle(models_abl_dir, sub)
        unweighted[nm] = np.asarray(P.predict(models_abl_dir, sub, b, ds_test), dtype=float)
    rows = []
    for model, variant, p in [("xgboost", "weighted", weighted["xgboost"]),
                              ("xgboost", "unweighted", unweighted["xgboost"]),
                              ("sequence", "weighted", weighted["sequence"]),
                              ("sequence", "unweighted", unweighted["sequence"])]:
        a = fit_intercept(y, p)
        for strat, pp in [("Z", p), ("R1", expit(a + logit(p)))]:
            r = discrim_row(y, pp)
            r.update({"model": model, "variant": variant, "strategy": strat,
                      "recal_intercept": round(a, 4), "n": int(len(y)),
                      "n_pos": int(np.sum(y))})
            rows.append(r)
    pd.DataFrame(rows).to_csv(out / "external_ablation.csv", index=False)
    return rows


# ---- alarm driver (reuses the frozen simulate_alarms exactly as L4 does) --------
def per_case_alarm_contribs(ds, probs, threshold):
    """Precompute each case's additive alarm contributions ONCE at `threshold`.
    Returns {case_id: dict of counts + per-case lead median}. Pooled metrics are
    sums of these counts (+ median of the per-case lead medians), so a patient-
    clustered bootstrap can be evaluated by summing precomputed contributions
    instead of re-simulating every draw -- identical result, O(patients) per draw."""
    df = pd.DataFrame({"case_id": ds["case_id"], "t": ds["t"], "p": probs})
    contribs = {}
    for cid, g in df.groupby("case_id", sort=False):
        es = ds["event_starts"].get(cid, np.array([], dtype=int))
        r = simulate_alarms(g["t"].to_numpy(), g["p"].to_numpy(),
                            np.ones(len(g), bool), es, float(threshold),
                            silence=SILENCE_MIN, match_window=MATCH_WINDOW)
        contribs[cid] = {
            "n_decision_points": r["n_decision_points"], "n_alarms": r["n_alarms"],
            "n_valid_alarms": r["n_valid_alarms"], "n_extra_alarms": r["n_extra_alarms"],
            "n_detectable_events": r["n_detectable_events"],
            "n_detected_events": r["n_detected_events"],
            "lead_time_median": r["lead_time_median"]}
    return contribs


def pool_contribs(case_list, contribs):
    """Combine per-case contributions (case_list may repeat cases, for bootstrap)."""
    agg = {"n_decision_points": 0, "n_alarms": 0, "n_valid_alarms": 0,
           "n_extra_alarms": 0, "n_detectable_events": 0, "n_detected_events": 0}
    lead = []
    for cid in case_list:
        c = contribs[cid]
        for k in agg:
            agg[k] += c[k]
        if not np.isnan(c["lead_time_median"]):
            lead.append(c["lead_time_median"])
    hours = agg["n_decision_points"] / 60.0 if agg["n_decision_points"] else np.nan
    return {"event_detection_rate": (agg["n_detected_events"] / agg["n_detectable_events"])
                                     if agg["n_detectable_events"] else np.nan,
            "n_detectable_events": agg["n_detectable_events"],
            "extra_alarms_per_hour": agg["n_extra_alarms"] / hours if hours else np.nan,
            "alarm_ppv": agg["n_valid_alarms"] / agg["n_alarms"] if agg["n_alarms"] else np.nan,
            "lead_time_median": float(np.median(lead)) if lead else np.nan,
            "n_alarms": agg["n_alarms"]}


def alarm_metrics_at(ds, probs, threshold):
    """Pooled alarm metrics over the whole dataset at `threshold`. Per-case event
    starts come from ds['event_starts'] (NOT folded into decision rows); the
    extra-alarms/h denominator is decision points / 60, matching
    L4_internal_eval.internal_alarms exactly."""
    contribs = per_case_alarm_contribs(ds, probs, threshold)
    m = pool_contribs(list(contribs.keys()), contribs)
    m["threshold"] = float(threshold)
    return m


# ---- (2) prespecified local threshold reselection -----------------------------
def select_threshold_under_facap(ds_cal, probs_cal, fa_cap=FA_CAP):
    """PRESPECIFIED objective (fixed before touching the locked test): among MOVER-CAL
    thresholds whose extra-alarms/h <= fa_cap, pick the one that MAXIMISES event detection,
    breaking ties toward the HIGHER threshold (fewer alarms). Candidate grid = subsampled
    distinct cal probabilities."""
    cand = np.unique(probs_cal)
    if len(cand) > 500:
        cand = cand[:: max(1, len(cand) // 500)]
    best = None
    for thr in cand:
        m = alarm_metrics_at(ds_cal, probs_cal, float(thr))
        eah = m["extra_alarms_per_hour"]
        if eah == eah and eah <= fa_cap:  # not NaN and within cap
            det = m["event_detection_rate"] if m["event_detection_rate"] == m["event_detection_rate"] else -1.0
            # primary: maximise detection; tie-break: prefer the higher threshold (fewer alarms)
            key = (det, float(thr))
            if best is None or key > best[0]:
                best = (key, float(thr), m)
    if best is None:
        # no candidate meets the cap (alarm rate is monotone-decreasing in threshold, so even
        # the highest threshold exceeds fa_cap). Fall back to the HIGHEST threshold = closest
        # to the cap = fewest false alarms; report cap_met=False so the caller flags it honestly.
        thr = float(cand.max())
        return thr, alarm_metrics_at(ds_cal, probs_cal, thr), False
    return best[1], best[2], True


def analysis_threshold_reselection(ds_cal, ds_test, model, frozen_thr, out):
    """Three operating points on the SAME locked test set:
    (a) zero-shot frozen threshold; (b) recalibrated + stale (mapped) frozen threshold;
    (c) recalibrated + locally reselected threshold. Recalibration intercept a is fitted
    on the MOVER CAL set (not the locked test) -> no peeking."""
    p_cal = predict_all(ds_cal["_models_dir"], ds_cal, [model])[model]
    p_test = predict_all(ds_test["_models_dir"], ds_test, [model])[model]
    a = fit_intercept(ds_cal["y"], p_cal)  # intercept fitted on CAL, applied to TEST
    mapped_thr = float(expit(a + logit(np.array([frozen_thr])))[0])
    p_cal_r = expit(a + logit(p_cal))
    p_test_r = expit(a + logit(p_test))
    sel_thr, _cal_m, cap_met = select_threshold_under_facap(ds_cal, p_cal_r, FA_CAP)
    rows = [
        {"operating_point": "zero_shot_frozen_threshold", "recalibrated": False,
         "cap_met_on_cal": "", **alarm_metrics_at(ds_test, p_test, frozen_thr)},
        {"operating_point": "recal_stale_mapped_threshold", "recalibrated": True,
         "cap_met_on_cal": "", **alarm_metrics_at(ds_test, p_test_r, mapped_thr)},
        {"operating_point": "recal_local_reselected_threshold", "recalibrated": True,
         "cap_met_on_cal": bool(cap_met), **alarm_metrics_at(ds_test, p_test_r, sel_thr)},
    ]
    df = pd.DataFrame(rows)
    df["model"] = model
    df["recal_intercept_cal"] = round(a, 4)
    df["prespecified_objective"] = f"max event detection s.t. extra_alarms/h<={FA_CAP} on MOVER cal set"
    df.to_csv(out / "threshold_reselection.csv", index=False)
    return {"model": model, "a": a, "frozen_thr": frozen_thr, "mapped_thr": mapped_thr,
            "sel_thr": sel_thr, "p_test": p_test, "p_test_r": p_test_r}


# ---- (3) patient-clustered bootstrap CIs for alarm metrics ---------------------
def analysis_alarm_cis(ds_test, operating_points, out):
    """operating_points: list of (name, probs_array, threshold). Patient-clustered
    bootstrap: resample PATIENTS (patient_group_id), not windows, so a patient's many
    overlapping windows always move together. Per-case alarm contributions are
    precomputed ONCE per operating point and summed per draw (identical result to
    re-simulating, but O(patients) per draw instead of O(windows))."""
    rng = np.random.default_rng(SEED)
    pids = np.asarray(ds_test["patient_group_id"], dtype=object)
    cids = np.asarray(ds_test["case_id"], dtype=object)
    uniq_pid = np.unique(pids)
    # cases belonging to each patient (a patient may contribute several cases)
    cases_by_pid = {u: list(pd.unique(cids[pids == u])) for u in uniq_pid}
    rows = []
    for name, probs, thr in operating_points:
        contribs = per_case_alarm_contribs(ds_test, probs, thr)
        acc = {"event_detection_rate": [], "extra_alarms_per_hour": [],
               "alarm_ppv": [], "lead_time_median": []}
        for _ in range(N_BOOT):
            samp = rng.choice(uniq_pid, size=len(uniq_pid), replace=True)
            case_list = [c for u in samp for c in cases_by_pid[u]]
            m = pool_contribs(case_list, contribs)
            for k in acc:
                acc[k].append(m[k])
        for k, vals in acc.items():
            vals = np.array(vals, float); vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                continue
            rows.append({"operating_point": name, "metric": k,
                         "median": round(float(np.median(vals)), 4),
                         "lo": round(float(np.percentile(vals, 2.5)), 4),
                         "hi": round(float(np.percentile(vals, 97.5)), 4),
                         "n_boot": int(len(vals))})
    pd.DataFrame(rows).to_csv(out / "alarm_metrics_ci.csv", index=False)


# ---- (4) external decision-curve / net-benefit --------------------------------
def analysis_decision_curve(ds_test, probs_z, probs_r, out):
    """Decision point = eligible window at minute t. y_point=1 if a NEW event starts in
    (t, t+HORIZON_MIN] for that case. NB = TP/N - FP/N*(p_t/(1-p_t))."""
    cids = np.asarray(ds_test["case_id"]); ts = np.asarray(ds_test["t"])
    y = np.zeros(len(ts), dtype=int)
    order = np.argsort(cids, kind="mergesort")
    for cid in np.unique(cids):
        sel = np.where(cids == cid)[0]
        es = np.sort(np.asarray(ds_test["event_starts"].get(cid, np.array([], dtype=int))))
        if len(es) == 0:
            continue
        tt = ts[sel]
        hit = np.array([np.any((es > t0) & (es <= t0 + HORIZON_MIN)) for t0 in tt])
        y[sel[hit]] = 1
    N = len(y); prev = float(np.mean(y))
    rows = []
    for label, p in [("zero_shot", probs_z), ("recalibrated", probs_r)]:
        for pt in DCA_THRESHOLDS:
            flag = np.asarray(p) >= pt
            tp = int(np.sum(flag & (y == 1))); fp = int(np.sum(flag & (y == 0)))
            nb = tp / N - fp / N * (pt / (1 - pt))
            rows.append({"strategy": label, "threshold": float(pt),
                         "net_benefit": round(float(nb), 6), "n_flagged": int(flag.sum())})
    for pt in DCA_THRESHOLDS:
        rows.append({"strategy": "treat_all", "threshold": float(pt),
                     "net_benefit": round(float(prev - (1 - prev) * (pt / (1 - pt))), 6),
                     "n_flagged": N})
        rows.append({"strategy": "treat_none", "threshold": float(pt),
                     "net_benefit": 0.0, "n_flagged": 0})
    pd.DataFrame(rows).to_csv(out / "decision_curve.csv", index=False)
    return {"point_prevalence": prev, "n_points": N}


def suppress_small_cells(out):
    """Blank any count column < SUPPRESS_N (and n<5 pos) in every returned CSV.
    Rates/thresholds are kept; only raw small counts are masked, matching the
    project's n<5 small-cell suppression rule."""
    COUNT_COLS = {"n", "n_pos", "n_alarms", "n_detectable_events", "n_flagged"}
    for f in sorted(out.glob("*.csv")):
        df = pd.read_csv(f)
        for c in df.columns:
            if c in COUNT_COLS and pd.api.types.is_numeric_dtype(df[c]):
                mask = (df[c] > 0) & (df[c] < SUPPRESS_N)
                if mask.any():
                    df[c] = df[c].astype(object)
                    df.loc[mask, c] = f"suppressed(<{SUPPRESS_N})"
        df.to_csv(f, index=False)


def load_datasets(path):
    with open(path, "rb") as fh:
        data = pickle.load(fh)
    for k in ("cal", "test"):
        if k not in data or data[k] is None:
            raise SystemExit(f"datasets pickle missing '{k}' subset: {path}")
        req = {"X_map", "X_hr", "y", "case_id", "patient_group_id", "t", "event_starts"}
        missing = req - set(data[k].keys())
        if missing:
            raise SystemExit(f"'{k}' subset missing keys {missing}")
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="outputs/mover_datasets.pkl",
                    help="host per-window datasets pickle (cal + test).")
    ap.add_argument("--models", default="models", help="frozen WEIGHTED bundles dir")
    ap.add_argument("--models_ablation", default="models_ablation",
                    help="frozen UNWEIGHTED bundles dir (shipped with this package)")
    ap.add_argument("--thresholds", default="models/thresholds.json")
    ap.add_argument("--model", default="xgboost",
                    help="model for threshold/DCA/alarm-CI analyses (xgboost|sequence)")
    ap.add_argument("--out", default="outputs/v11_host_return")
    args = ap.parse_args()

    models_dir = Path(args.models); models_abl = Path(args.models_ablation)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data = load_datasets(args.datasets)
    ds_cal, ds_test = data["cal"], data["test"]
    ds_cal["_models_dir"] = models_dir; ds_test["_models_dir"] = models_dir
    thr = json.load(open(args.thresholds))
    frozen_thr = float(thr[args.model])

    # (1) external unweighted ablation
    analysis_external_ablation(ds_test, models_dir, models_abl, out)
    # (2) prespecified local threshold reselection
    rs = analysis_threshold_reselection(ds_cal, ds_test, args.model, frozen_thr, out)
    # (3) patient-clustered bootstrap CIs at the three operating points
    analysis_alarm_cis(ds_test, [
        ("zero_shot_frozen_threshold", rs["p_test"], rs["frozen_thr"]),
        ("recal_stale_mapped_threshold", rs["p_test_r"], rs["mapped_thr"]),
        ("recal_local_reselected_threshold", rs["p_test_r"], rs["sel_thr"]),
    ], out)
    # (4) external decision curve / net benefit
    dca = analysis_decision_curve(ds_test, rs["p_test"], rs["p_test_r"], out)

    (out / "RUN_META.json").write_text(json.dumps({
        "model_for_threshold_dca": args.model, "frozen_threshold": frozen_thr,
        "recal_intercept_cal": round(rs["a"], 4), "mapped_threshold": round(rs["mapped_thr"], 6),
        "reselected_threshold": round(rs["sel_thr"], 6), "FA_CAP_per_hour": FA_CAP,
        "HORIZON_MIN": HORIZON_MIN, "N_BOOT": N_BOOT, "SEED": SEED,
        "dca_point_prevalence": round(dca["point_prevalence"], 4),
        "n_test_windows": int(len(ds_test["y"])), "n_cal_windows": int(len(ds_cal["y"])),
    }, indent=2))

    suppress_small_cells(out)
    print(f"[v11_host_run] wrote aggregate, n<{SUPPRESS_N}-suppressed returns to {out}")
    print("Review every *.csv for residual small cells, then return the whole folder.")


if __name__ == "__main__":
    main()



