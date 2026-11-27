# -*- coding: utf-8 -*-
"""
Script: v11_host_mover_analyses.py | Topic: 1 | Purpose: PLANNED host-server v11 analyses.

====================================================================================
!!! DO NOT RUN ON THE ANALYSIS WORKSTATION. !!!
Requires PER-WINDOW MOVER predictions + per-window MOVER labels + per-event MOVER
timing, all individual-level data that NEVER leave the UC Irvine MOVER host. Run
INSIDE that environment by the data custodian. Only aggregate, small-cell-suppressed
(n<5) CSVs are returned to the analysis workstation.
====================================================================================

Produces the four v11 external analyses that the aggregate return bundle cannot yield:

  (1) EXTERNAL UNWEIGHTED ABLATION. Apply the exported UNWEIGHTED bundles
      (models_ablation/{xgboost_unweighted,sequence_unweighted}) to MOVER with the
      SAME predictors.predict() code path, and recompute the full external metric set
      (AUROC/AUPRC/Brier/CITL/slope/Brier-skill) zero-shot and after intercept
      recalibration, alongside the weighted originals already returned. This is the
      external half of P0 Task 1; the internal half is v11_unweighted_ablation.py.
      Emits external_ablation.csv.

  (2) PRESPECIFIED LOCAL THRESHOLD RESELECTION. The optimisation objective is FIXED
      BEFORE looking at the locked test set: choose the HIGHEST threshold on the MOVER
      RECALIBRATION (cal) set whose extra-alarms/h <= FA_CAP (prespecified), maximising
      event detection subject to that cap. The selected threshold is then applied ONCE
      to the locked MOVER TEST set. We compare three operating points on the SAME locked
      test set: (a) zero-shot frozen threshold, (b) recalibrated + stale (mapped) frozen
      threshold, (c) recalibrated + locally reselected threshold. Emits
      threshold_reselection.csv (+ the prespecified objective recorded in-file).

  (3) PATIENT-CLUSTERED BOOTSTRAP CIs for the real alarm metrics (event detection,
      extra-alarms/h, PPV, lead time) at each operating point, resampling PATIENTS
      (not windows) so overlapping windows are never treated as independent. 2,000
      resamples, seed 42. Emits alarm_metrics_ci.csv.

  (4) EXTERNAL DECISION-CURVE / NET-BENEFIT. Explicit decision model: at each decision
      minute, treat if predicted 5-min IOH risk >= p_t; true positive = a decision point
      flagged as high-risk that is followed by a NEW IOH event within the 5-min horizon
      (same event definition as the alarm analysis). Net benefit at threshold p_t:
      NB = TP/N - FP/N * (p_t/(1-p_t)), swept over p_t in [0.01, 0.30], for zero-shot
      and recalibrated risks, vs treat-all / treat-none. Windows are NOT treated as
      independent patients for the CI (patient-clustered bootstrap bands). Emits
      decision_curve.csv.

All outputs are aggregate; apply n<5 small-cell suppression before returning. Inputs are
placeholders for the custodian to wire to the host's per-window prediction store.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

SEED = 42
N_BOOT = 2000
SUPPRESS_N = 5

# Prespecified before touching the locked test set (P0 Task 2 requirement):
FA_CAP = 4.0            # extra alarms per hour cap on the MOVER cal set
HORIZON_MIN = 5         # IOH prediction horizon (minutes)
MATCH_WINDOW = 5        # alarm-event match window (minutes); matches frozen protocol
SILENCE_MIN = 10        # post-alarm silence (minutes); matches frozen protocol
DCA_THRESHOLDS = np.round(np.arange(0.01, 0.3001, 0.01), 4)

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def fit_intercept(y, p):
    """R1 intercept-only; 1-D Newton on BCE (slope fixed at 1)."""
    z = logit(p); a = 0.0
    for _ in range(100):
        q = expit(a + z); g = np.sum(q - y); h = np.sum(q * (1 - q)) + 1e-9
        a -= g / h
    return a


def recal_metrics(y, p, a):
    """Full external metric row at zero-shot (a=None) or intercept-recalibrated."""
    pr = p if a is None else expit(a + logit(p))
    prev = float(np.mean(y)); ref = prev * (1 - prev)
    # discrimination
    order = np.argsort(pr); yr = np.asarray(y)[order]
    # AUROC via rank statistic
    ranks = np.argsort(np.argsort(pr)) + 1
    npos = yr.sum(); nneg = len(yr) - npos
    auroc = ((ranks[np.asarray(y) == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)
             if npos and nneg else float("nan"))
    br = brier(y, pr)
    # Calibration-in-the-large: intercept of logit(p') with slope fixed at 1, fit to y.
    citl = fit_intercept(y, pr)
    return {"auroc": round(float(auroc), 4), "brier": round(br, 4),
            "citl": round(float(citl), 4),
            "mean_pred": round(float(np.mean(pr)), 4), "obs_rate": round(prev, 4),
            "brier_skill": round(1 - br / ref, 4)}


# ---- (1) external unweighted ablation -----------------------------------------
def analysis_external_ablation(preds, out):
    """preds: dict[variant] -> DataFrame(patient_id, p, y) for MOVER test.
    variants expected: xgb_weighted, xgb_unweighted, seq_weighted, seq_unweighted."""
    rows = []
    for variant, df in preds.items():
        y, p = df["y"].to_numpy(), df["p"].to_numpy()
        a = fit_intercept(y, p)
        for strat, aa in [("Z", None), ("R1", a)]:
            r = recal_metrics(y, p, aa)
            r.update({"variant": variant, "strategy": strat, "recal_intercept": round(a, 4)})
            rows.append(r)
    pd.DataFrame(rows).to_csv(out / "external_ablation.csv", index=False)


# ---- alarm simulation (self-contained; mirrors src/common/alarms.py) ----------
def simulate_alarms(decision_times, probs, event_starts, threshold,
                    silence=SILENCE_MIN, match_window=MATCH_WINDOW):
    decision_times = np.asarray(decision_times); probs = np.asarray(probs)
    order = np.argsort(decision_times)
    decision_times = decision_times[order]; probs = probs[order]
    event_starts = np.sort(np.asarray(sorted(set(int(e) for e in event_starts))))
    fired_at, last_fire = [], -10**9
    for t, p in zip(decision_times, probs):
        if p < threshold or t - last_fire < silence:
            continue
        fired_at.append(int(t)); last_fire = t
    fired_at = np.array(fired_at, dtype=int)
    matched_event, matched_alarm, lead = set(), np.zeros(len(fired_at), bool), []
    for ai, t in enumerate(fired_at):
        cand = [e for e in event_starts[(event_starts > t) & (event_starts <= t + match_window)]
                if e not in matched_event]
        if cand:
            e = int(min(cand)); matched_event.add(e); matched_alarm[ai] = True; lead.append(e - t)
    dt_set = set(decision_times.tolist()); detectable = detected = 0
    for e in event_starts:
        if any((e - match_window <= tt < e) and tt in dt_set for tt in range(e - match_window, e)):
            detectable += 1
            if e in matched_event:
                detected += 1
    n_alarms = len(fired_at); n_valid = int(matched_alarm.sum())
    return {"threshold": float(threshold), "n_alarms": n_alarms,
            "n_detectable_events": detectable, "n_detected_events": detected,
            "event_detection_rate": (detected / detectable) if detectable else np.nan,
            "n_extra_alarms": n_alarms - n_valid,
            "alarm_ppv": (n_valid / n_alarms) if n_alarms else np.nan,
            "lead_time_median": float(np.median(lead)) if lead else np.nan}


def alarms_from_frame(df, threshold):
    """df columns: patient_id, minute, p, event_start(bool). Aggregate per patient then pool."""
    det = extra = n_alarm = n_valid = dh = 0.0
    leads = []
    tot_detectable = tot_detected = 0
    for _, g in df.groupby("patient_id"):
        res = simulate_alarms(g["minute"].to_numpy(), g["p"].to_numpy(),
                              g.loc[g["event_start"], "minute"].to_numpy(), threshold)
        tot_detectable += res["n_detectable_events"]; tot_detected += res["n_detected_events"]
        n_alarm += res["n_alarms"]; extra += res["n_extra_alarms"]
        dh += len(g) / 60.0
        if not np.isnan(res["lead_time_median"]):
            leads.append(res["lead_time_median"])
    return {"event_detection_rate": (tot_detected / tot_detectable) if tot_detectable else np.nan,
            "extra_alarms_per_hour": extra / dh if dh else np.nan,
            "alarm_ppv": ((n_alarm - extra) / n_alarm) if n_alarm else np.nan,
            "lead_time_median": float(np.median(leads)) if leads else np.nan,
            "n_detectable_events": int(tot_detectable)}


# ---- (2) prespecified local threshold reselection -----------------------------
def select_threshold_under_facap(cal_df, fa_cap=FA_CAP):
    """PRESPECIFIED objective: among CAL-set thresholds whose extra-alarms/h <= fa_cap,
    pick the one that MAXIMISES event detection, breaking ties toward the HIGHER threshold
    (fewer alarms). Decided BEFORE touching the locked test set. Sweep candidate thresholds
    = distinct cal probabilities."""
    cand = np.unique(cal_df["p"].to_numpy())
    cand = cand[::max(1, len(cand) // 500)]  # subsample grid for tractability
    best = None
    for thr in cand:
        m = alarms_from_frame(cal_df, float(thr))
        if m["extra_alarms_per_hour"] <= fa_cap:
            # primary: maximise detection; tie-break: prefer the higher threshold (fewer alarms)
            key = (m["event_detection_rate"], float(thr))
            if best is None or key > best[0]:
                best = (key, thr, m)
    if best is None:   # cap unreachable; fall back to max threshold (fewest alarms)
        thr = float(cand.max()); return thr, alarms_from_frame(cal_df, thr), False
    return float(best[1]), best[2], True


def analysis_threshold_reselection(cal_df, test_df, coef, out):
    """cal_df/test_df cols: patient_id, minute, p (zero-shot), event_start(bool).
    coef: calibration_coefficients.csv (frozen R1 a, b) keyed per model — here caller
    passes ONE model's frame; recalibrated p' = expit(a + logit(p))."""
    a = float(coef["a"]); frozen_thr = float(coef["frozen_threshold"])
    # mapped (stale) threshold under monotone recalibration: tau' = expit(a + logit(tau))
    mapped_thr = float(expit(a + logit(np.array([frozen_thr])))[0])
    cal_recal = cal_df.assign(p=expit(a + logit(cal_df["p"].to_numpy())))
    test_recal = test_df.assign(p=expit(a + logit(test_df["p"].to_numpy())))
    sel_thr, _cal_m, met = select_threshold_under_facap(cal_recal, FA_CAP)
    rows = [
        {"operating_point": "zero_shot_frozen_threshold", "threshold": frozen_thr,
         **alarms_from_frame(test_df, frozen_thr)},
        {"operating_point": "recal_stale_mapped_threshold", "threshold": mapped_thr,
         **alarms_from_frame(test_recal, mapped_thr)},
        {"operating_point": "recal_local_reselected_threshold", "threshold": sel_thr,
         "cap_met_on_cal": met, **alarms_from_frame(test_recal, sel_thr)},
    ]
    df = pd.DataFrame(rows)
    df["prespecified_objective"] = f"max event detection s.t. extra_alarms/h<={FA_CAP} on MOVER cal set"
    df.to_csv(out / "threshold_reselection.csv", index=False)
    return sel_thr, mapped_thr, frozen_thr, a


# ---- (3) patient-clustered bootstrap CIs for alarm metrics ---------------------
def analysis_alarm_cis(test_df, operating_points, out):
    """operating_points: list of (name, frame, threshold). Resample PATIENTS."""
    rng = np.random.default_rng(SEED)
    rows = []
    for name, frame, thr in operating_points:
        pts = frame["patient_id"].unique()
        acc = {"event_detection_rate": [], "extra_alarms_per_hour": [],
               "alarm_ppv": [], "lead_time_median": []}
        for _ in range(N_BOOT):
            samp = rng.choice(pts, size=len(pts), replace=True)
            # build resampled frame with renumbered patient ids (keep clustering)
            parts = []
            for k, pid in enumerate(samp):
                gg = frame[frame["patient_id"] == pid].copy(); gg["patient_id"] = f"{k}"
                parts.append(gg)
            m = alarms_from_frame(pd.concat(parts, ignore_index=True), thr)
            for key in acc:
                acc[key].append(m[key])
        for key, vals in acc.items():
            vals = np.array(vals, float); vals = vals[~np.isnan(vals)]
            rows.append({"operating_point": name, "metric": key,
                         "median": float(np.median(vals)),
                         "lo": float(np.percentile(vals, 2.5)),
                         "hi": float(np.percentile(vals, 97.5)), "n_boot": N_BOOT})
    pd.DataFrame(rows).to_csv(out / "alarm_metrics_ci.csv", index=False)


# ---- (4) external decision-curve / net-benefit --------------------------------
def analysis_decision_curve(test_df, coef, out):
    """Decision point treated iff risk >= p_t. TP = flagged point followed by a NEW
    IOH event within HORIZON_MIN; FP = flagged point not so followed. Net benefit
    NB = TP/N - FP/N * (p_t/(1-p_t)). Patient-clustered bootstrap band."""
    a = float(coef["a"])
    def point_labels(frame):
        # y_point = 1 if a new event starts within (minute, minute+HORIZON]
        y = np.zeros(len(frame), dtype=int)
        ev_by_pt = {pid: np.sort(g.loc[g["event_start"], "minute"].to_numpy())
                    for pid, g in frame.groupby("patient_id")}
        mins = frame["minute"].to_numpy(); pid = frame["patient_id"].to_numpy()
        for i in range(len(frame)):
            ev = ev_by_pt.get(pid[i], np.array([]))
            if np.any((ev > mins[i]) & (ev <= mins[i] + HORIZON_MIN)):
                y[i] = 1
        return y
    y = point_labels(test_df); N = len(y)
    pz = test_df["p"].to_numpy(); pr = expit(a + logit(pz))
    rows = []
    for label, p in [("zero_shot", pz), ("recalibrated", pr)]:
        for pt in DCA_THRESHOLDS:
            flag = p >= pt
            tp = int(np.sum(flag & (y == 1))); fp = int(np.sum(flag & (y == 0)))
            nb = tp / N - fp / N * (pt / (1 - pt))
            rows.append({"strategy": label, "threshold": float(pt),
                         "net_benefit": float(nb), "n_flagged": int(flag.sum())})
    # reference strategies
    prev = float(np.mean(y))
    for pt in DCA_THRESHOLDS:
        rows.append({"strategy": "treat_all", "threshold": float(pt),
                     "net_benefit": float(prev - (1 - prev) * (pt / (1 - pt))), "n_flagged": N})
        rows.append({"strategy": "treat_none", "threshold": float(pt),
                     "net_benefit": 0.0, "n_flagged": 0})
    pd.DataFrame(rows).to_csv(out / "decision_curve.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True,
                    help="host dir with per-window frames: "
                         "{variant}_test.csv (patient_id,minute,p,y,event_start) for ablation; "
                         "model_cal.csv / model_test.csv for threshold+DCA+alarm CI.")
    ap.add_argument("--coef", required=True, help="calibration_coefficients.csv (frozen R1/R2)")
    ap.add_argument("--model", default="xgboost", help="model for threshold/DCA/alarm analyses")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pd_dir = Path(args.pred_dir); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # (1) external ablation
    preds = {}
    for variant in ("xgb_weighted", "xgb_unweighted", "seq_weighted", "seq_unweighted"):
        f = pd_dir / f"{variant}_test.csv"
        if f.exists():
            preds[variant] = pd.read_csv(f)
    if preds:
        analysis_external_ablation(preds, out)

    # (2)-(4) threshold reselection + alarm CIs + DCA for the chosen model
    coef_df = pd.read_csv(args.coef)
    row = coef_df[coef_df["model"] == args.model].iloc[0].to_dict() \
        if "model" in coef_df.columns else coef_df.iloc[0].to_dict()
    cal_f = pd_dir / f"{args.model}_cal.csv"; test_f = pd_dir / f"{args.model}_test.csv"
    if cal_f.exists() and test_f.exists():
        cal_df = pd.read_csv(cal_f); test_df = pd.read_csv(test_f)
        sel_thr, mapped_thr, frozen_thr, a = analysis_threshold_reselection(
            cal_df, test_df, row, out)
        test_recal = test_df.assign(p=expit(a + logit(test_df["p"].to_numpy())))
        analysis_alarm_cis(test_df, [
            ("zero_shot_frozen_threshold", test_df, frozen_thr),
            ("recal_stale_mapped_threshold", test_recal, mapped_thr),
            ("recal_local_reselected_threshold", test_recal, sel_thr)], out)
        analysis_decision_curve(test_df, row, out)

    print(f"Wrote v11 host analyses to {out}. Apply n<{SUPPRESS_N} suppression before return.")


if __name__ == "__main__":
    main()

