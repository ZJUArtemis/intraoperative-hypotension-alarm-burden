# -*- coding: utf-8 -*-
"""
bspc_evallib.py | Topic 1 (1015_v1) | SHARED BSPC evaluation library.

This file is the single source of truth for every BSPC endpoint. It is imported
unchanged by (a) the local VitalDB driver and (b) the MOVER host package, so the
two centers are evaluated by byte-identical code.

PRESPECIFIED CONSTANTS (locked in SAP_BJAN_v1_2026-10-27.md before any new host run):
    BUDGETS          extra alarms per evaluable hour: 0.5, 1.0, 1.5 (PRIMARY), 2.0
    BUDGET_PRIMARY   1.5 extra alarms/h (sensitivity budgets: 0.5, 1.0, 2.0)
    LEAD_K_PRIMARY   actionability threshold = 3 minutes (secondary lead-conditioned
                     metric; the PRIMARY metric is unconditioned detection)
    N_BOOT           2,000 patient-clustered resamples
    SEED             42
    silence          10 min (primary); 5/15 in robustness only
    match window     5 min (frozen; unchanged)

PRIMARY ENDPOINT (BJAN revision; supersedes the 1.0/h lead>=3 BSPC endpoint)
    At 1.5 extra alarms per evaluable hour, the difference between the unweighted
    XGBoost and the unweighted MAP-only logistic model in the eligible-event
    DETECTION RATE: n_events_detected / n_events_detectable (the "alarm-eligible"
    denominator, matching the frozen KJA event_detection_rate = 57.9% headline).
    All-event coverage (denominator = all 34,168 events) is reported ALONGSIDE as a
    secondary metric, never as "sensitivity"; lead>=k detection remains secondary.

LEAD-TIME DEFINITION (frozen; matches KJA 2.5-min headline and L4_internal_eval)
    The headline lead time is the MEDIAN OF PER-CASE LEAD MEDIANS (each case
    contributes one median lead; the pooled statistic is the median of those), not
    the pooled event-level median. The pooled event-level median is also reported,
    explicitly labelled, as a supplement so the two are never confused.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

from common import alarm_eval as AE

BUDGETS = (0.5, 1.0, 1.5, 2.0)
BUDGET_PRIMARY = 1.5
LEAD_K_PRIMARY = 3
N_BOOT = 2000
SEED = 42
SILENCE_PRIMARY = 10
SILENCE_GRID = (5, 10, 15)
MATCH_WINDOW = 5
LEAD_KS = (1, 2, 3, 4, 5)
SUPPRESS_N = 5
N_THR_CANDIDATES = 40          # equal-mass grid on the adaptation-set score distribution


# ------------------------------------------------------------------ helpers
def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def brier(y, p):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def fit_intercept(y, p):
    """R1: logit(p') = a + logit(p); 1-D Newton on BCE."""
    z = logit(p); y = np.asarray(y, float); a = 0.0
    for _ in range(100):
        q = expit(a + z)
        g = np.sum(q - y); h = np.sum(q * (1 - q)) + 1e-9
        step = g / h
        a -= step
        if abs(step) < 1e-10:
            break
    return float(a)


def fit_intercept_slope(y, p):
    """R2: logit(p') = a + b*logit(p); Newton on (a, b)."""
    z = logit(p); y = np.asarray(y, float)
    a, b = 0.0, 1.0
    for _ in range(100):
        q = expit(a + b * z)
        r = q - y
        g = np.array([r.sum(), (r * z).sum()])
        w = q * (1 - q)
        h = np.array([[w.sum(), (w * z).sum()],
                      [(w * z).sum(), (w * z * z).sum()]]) + 1e-9 * np.eye(2)
        step = np.linalg.solve(h, g)
        a -= step[0]; b -= step[1]
        if np.max(np.abs(step)) < 1e-10:
            break
    if not np.isfinite(a) or not np.isfinite(b) or b <= 0:
        return float(a), 1.0
    return float(a), float(b)


def discrim_calib_row(y, p):
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(y, int); p = np.asarray(p, float)
    prev = float(y.mean()) if len(y) else float("nan")
    ref = prev * (1 - prev) if 0 < prev < 1 else float("nan")
    br = brier(y, p)
    out = {"n": int(len(y)), "n_pos": int(y.sum()), "pos_rate": round(prev, 5)}
    if 0 < y.sum() < len(y):
        out["auroc"] = round(float(roc_auc_score(y, p)), 4)
        out["ap"] = round(float(average_precision_score(y, p)), 4)
    else:
        out["auroc"] = float("nan"); out["ap"] = float("nan")
    out["brier"] = round(br, 5)
    out["citl"] = round(fit_intercept(y, p), 4)
    out["brier_skill"] = round(1 - br / ref, 4) if ref == ref and ref > 0 else float("nan")
    return out


# ------------------------------------------------ fast case preparation
def prepare_cases(ds, scores):
    """Precompute per-case sorted (times, scores, event_starts) ONCE so a
    threshold sweep does not re-group the dataframe."""
    scores = np.asarray(scores, float)
    t = np.asarray(ds["t"], int)
    df = pd.DataFrame({"case_id": ds["case_id"], "t": t})
    packs = {}
    for cid, idx in df.groupby("case_id", sort=False).indices.items():
        idx = np.asarray(idx)
        order = np.argsort(t[idx], kind="mergesort")
        idx = idx[order]
        es = np.sort(np.asarray(sorted(set(int(e) for e in ds["event_starts"].get(cid, []))),
                                dtype=int))
        packs[cid] = (t[idx], scores[idx], es)
    return packs


def _sim_prepared(pack, thr, silence=SILENCE_PRIMARY, match_window=MATCH_WINDOW):
    """Simulate one precomputed case at one threshold (same frozen rule)."""
    times, scores, es = pack
    if len(times) == 0:
        return None
    mask = scores >= thr
    if not mask.any():
        fired = np.empty(0, int)
    else:
        fi = np.flatnonzero(mask)
        ft = times[fi]
        out = []
        last = -10 ** 9
        for tt in ft:
            if tt - last < silence:
                continue
            out.append(int(tt)); last = int(tt)
        fired = np.asarray(out, int)

    matched = {}
    n_valid = 0
    leads = []
    for tt in fired:
        j = int(np.searchsorted(es, tt + 1, side="left"))
        while j < len(es) and es[j] <= tt + match_window:
            e = int(es[j])
            if e not in matched:
                matched[e] = int(tt); n_valid += 1; leads.append(e - int(tt)); break
            j += 1

    dt = set(times.tolist())
    n_det = 0
    for e in es:
        if any((e - m) in dt for m in range(match_window, 0, -1)):
            n_det += 1
    rec = {"n_decision_points": int(len(times)), "n_alarms": int(len(fired)),
           "n_valid_alarms": int(n_valid), "n_extra_alarms": int(len(fired) - n_valid),
           "n_events": int(len(es)), "n_events_detectable": int(n_det),
           "n_events_detected": int(len(matched)), "leads": leads}
    for k in LEAD_KS:
        rec[f"n_detected_lead_ge_{k}"] = int(sum(1 for v in leads if v >= k))
    return rec


def _pool(recs):
    """Pool a list of per-case records into the metric dict."""
    keys = ("n_decision_points", "n_alarms", "n_valid_alarms", "n_extra_alarms",
            "n_events", "n_events_detectable", "n_events_detected")
    agg = {k: 0 for k in keys}
    for k in keys:
        agg[k] = int(sum(r[k] for r in recs if r is not None))
    leads_pooled = [v for r in recs if r is not None for v in r["leads"]]
    # Per-case lead medians: each case with >=1 matched alarm contributes one median,
    # mirroring L4_internal_eval.internal_alarms so the headline lead time equals the
    # frozen KJA 2.5-min definition (median of per-case medians), NOT the pooled median.
    per_case_lead_medians = [float(np.median(r["leads"])) for r in recs
                             if r is not None and r["leads"]]
    hours = agg["n_decision_points"] / 60.0 if agg["n_decision_points"] else np.nan
    ne, nd = agg["n_events"], agg["n_events_detectable"]
    out = dict(agg)
    out["evaluable_hours"] = float(hours)
    out["extra_alarms_per_hour"] = (agg["n_extra_alarms"] / hours) if hours else np.nan
    out["total_alarms_per_hour"] = (agg["n_alarms"] / hours) if hours else np.nan
    out["alarm_ppv"] = (agg["n_valid_alarms"] / agg["n_alarms"]) if agg["n_alarms"] else np.nan
    out["detection_rate_detectable"] = (agg["n_events_detected"] / nd) if nd else np.nan
    out["coverage_all_events"] = (agg["n_events_detected"] / ne) if ne else np.nan
    # HEADLINE lead time = median of per-case lead medians (frozen KJA definition).
    out["lead_time_median_of_case_medians"] = (float(np.median(per_case_lead_medians))
                                               if per_case_lead_medians else np.nan)
    # SUPPLEMENT = pooled event-level median (explicitly labelled; never the headline).
    out["lead_time_median_pooled"] = (float(np.median(leads_pooled))
                                      if leads_pooled else np.nan)
    # Backwards-compatible alias kept = headline definition (was previously the pooled
    # median; repointed so existing readers get the frozen definition).
    out["lead_time_median"] = out["lead_time_median_of_case_medians"]
    for k in LEAD_KS:
        c = int(sum(r[f"n_detected_lead_ge_{k}"] for r in recs if r is not None))
        out[f"n_detected_lead_ge_{k}"] = c
        out[f"rate_lead_ge_{k}_detectable"] = (c / nd) if nd else np.nan
        out[f"rate_lead_ge_{k}_all_events"] = (c / ne) if ne else np.nan
    return out


def select_threshold_fast(packs, cap_extra_per_hour, lead_k=LEAD_K_PRIMARY,
                          silence=SILENCE_PRIMARY, match_window=MATCH_WINDOW,
                          n_candidates=N_THR_CANDIDATES,
                          objective="detection_rate_detectable"):
    """Budget-constrained threshold selection on an ADAPTATION set (fast path).

    PRIMARY objective (BJAN revision): maximise the eligible-event detection rate
    (`detection_rate_detectable` = n_detected / n_detectable) subject to
    extra alarms/h <= cap; ties -> higher threshold (fewer alarms). cap_met flags
    the fallback (highest threshold) when no candidate meets the cap.

    `objective` is a key of the pooled metric dict, exposed for sensitivity use;
    the prespecified default is the eligible-event detection rate. `lead_k` is kept
    for the secondary lead-conditioned analyses that pass objective explicitly.

    Because the 10-min silence makes detection vs threshold NON-monotone, every
    candidate is simulated in full (no binary search)."""
    all_scores = np.concatenate([p[1] for p in packs.values()])
    if len(all_scores) == 0:
        return float("nan"), None, False
    cand = np.unique(np.quantile(all_scores, np.linspace(0, 1, n_candidates)))
    best = None; best_m = None
    for thr in cand:
        recs = [_sim_prepared(p, float(thr), silence, match_window) for p in packs.values()]
        m = _pool(recs)
        eah = m["extra_alarms_per_hour"]
        if eah == eah and eah <= cap_extra_per_hour:
            key = (m[objective], float(thr))
            if key[0] == key[0] and (best is None or key > best):
                best = key; best_m = m
    if best is None:
        thr = float(cand.max())
        recs = [_sim_prepared(p, thr, silence, match_window) for p in packs.values()]
        return thr, _pool(recs), False
    return float(best[1]), best_m, True


def evaluate_at(packs, thr, silence=SILENCE_PRIMARY, match_window=MATCH_WINDOW):
    """Evaluate at a fixed (preselected) threshold; returns pooled metrics + per-case recs."""
    recs = {cid: _sim_prepared(p, float(thr), silence, match_window) for cid, p in packs.items()}
    m = _pool(list(recs.values()))
    return m, recs


# --------------------------------------------- Experiment A budget table
def budget_table_for_models(dsva, dste, pva, pte, H, center,
                            budgets=BUDGETS, silence=SILENCE_PRIMARY,
                            match_window=MATCH_WINDOW, tag=""):
    """For every model and every budget: select the threshold on the ADAPTATION set
    (dsva/pva) under the budget, evaluate ONCE on the held-out set (dste/pte).

    Returns (rows, contribs_by) where contribs_by[(model, budget)] = per-case recs
    on the held-out set (for the paired bootstrap).
    """
    rows, contribs_by = [], {}
    packs_va = {nm: prepare_cases(dsva, pva[nm]) for nm in pva}
    packs_te = {nm: prepare_cases(dste, pte[nm]) for nm in pte}
    for nm in pva:
        for bud in budgets:
            thr, m_cal, cap_met = select_threshold_fast(packs_va[nm], bud, silence=silence,
                                                        match_window=match_window)
            m_te, recs = evaluate_at(packs_te[nm], thr, silence=silence,
                                     match_window=match_window)
            contribs_by[(nm, float(bud))] = recs
            row = {"center": center, "horizon": H, "model": nm, "budget": float(bud),
                   "tag": tag, "threshold": round(thr, 6),
                   "cap_met_on_adaptation": bool(cap_met),
                   "cal_extra_alarms_per_hour": round(float(m_cal["extra_alarms_per_hour"]), 4)
                   if m_cal else np.nan}
            for k, v in m_te.items():
                row[k] = round(float(v), 6) if isinstance(v, (int, float, np.floating)) else v
            rows.append(row)
    return rows, contribs_by


# --------------------------------------------- paired patient-clustered bootstrap
def _contrib_matrix(recs_by_model, case_order):
    """Build {model: {metric: int64 array over case_order}} from per-case recs."""
    keys = ["n_decision_points", "n_alarms", "n_valid_alarms", "n_extra_alarms",
            "n_events", "n_events_detectable", "n_events_detected"] + \
           [f"n_detected_lead_ge_{k}" for k in LEAD_KS]
    mats = {}
    for nm, recs in recs_by_model.items():
        d = {k: np.zeros(len(case_order), dtype=np.int64) for k in keys}
        for i, cid in enumerate(case_order):
            r = recs.get(cid)
            if r is None:
                continue
            for k in keys:
                d[k][i] = int(r[k])
        mats[nm] = d
    return mats


def _metrics_from_totals(tot):
    nd = tot["n_events_detectable"]; ne = tot["n_events"]; hours = tot["n_decision_points"] / 60.0
    return {
        **{f"rate_lead_ge_{k}_all_events": (tot[f"n_detected_lead_ge_{k}"] / ne) if ne else np.nan
           for k in LEAD_KS},
        **{f"rate_lead_ge_{k}_detectable": (tot[f"n_detected_lead_ge_{k}"] / nd) if nd else np.nan
           for k in LEAD_KS},
        "coverage_all_events": (tot["n_events_detected"] / ne) if ne else np.nan,
        "detection_rate_detectable": (tot["n_events_detected"] / nd) if nd else np.nan,
        "extra_alarms_per_hour": (tot["n_extra_alarms"] / hours) if hours else np.nan,
        "alarm_ppv": (tot["n_valid_alarms"] / tot["n_alarms"]) if tot["n_alarms"] else np.nan,
    }


def paired_bootstrap(dste, contribs_by, H, center, n_boot=N_BOOT, seed=SEED,
                     reference="map_only"):
    """Patient-clustered paired bootstrap of metric DIFFERENCES at each budget.
    Model X minus reference, same resampled patients for both (paired)."""
    pids = np.asarray(dste["patient_group_id"], dtype=object)
    cids = np.asarray(dste["case_id"], dtype=object)
    case_order = list(pd.unique(cids))
    idx_of = {c: i for i, c in enumerate(case_order)}
    # patient -> case positions
    pats = {}
    for cid in case_order:
        pids_of = np.unique(pids[cids == cid])
        for p in pids_of:
            pats.setdefault(p, []).append(idx_of[cid])
    uniq_pat = list(pats.keys())
    pat_cases = {p: np.asarray(v, dtype=np.int64) for p, v in pats.items()}
    rng = np.random.default_rng(seed)

    by_budget = {}
    for (nm, bud), recs in contribs_by.items():
        by_budget.setdefault(bud, {})[nm] = recs

    rows = []
    for bud, recs_by_model in sorted(by_budget.items()):
        if reference not in recs_by_model:
            continue
        mats = _contrib_matrix(recs_by_model, case_order)
        models = list(recs_by_model.keys())
        # draw multiplicities once per replicate (shared across models -> paired)
        mults = []
        for _ in range(n_boot):
            drawn = rng.choice(len(uniq_pat), size=len(uniq_pat), replace=True)
            cases = np.concatenate([pat_cases[uniq_pat[d]] for d in drawn])
            mults.append(np.bincount(cases, minlength=len(case_order)))
        # point estimates
        point = {}
        for nm in models:
            tot = {k: int(v.sum()) for k, v in mats[nm].items()}
            point[nm] = _metrics_from_totals(tot)
        metrics = ["coverage_all_events"] + [f"rate_lead_ge_{k}_all_events" for k in LEAD_KS] + \
                  ["detection_rate_detectable", "extra_alarms_per_hour", "alarm_ppv"]
        for nm in models:
            if nm == reference:
                continue
            for met in metrics:
                diffs = []
                for mult in mults:
                    a = _metrics_from_totals({k: int(v @ mult) for k, v in mats[nm].items()})[met]
                    b = _metrics_from_totals({k: int(v @ mult) for k, v in mats[reference].items()})[met]
                    if a == a and b == b:
                        diffs.append(a - b)
                if not diffs:
                    continue
                diffs = np.asarray(diffs)
                rows.append({
                    "center": center, "horizon": H, "budget": float(bud),
                    "contrast": f"{nm} - {reference}", "metric": met,
                    "point_model": round(point[nm][met], 6),
                    "point_reference": round(point[reference][met], 6),
                    "difference": round(point[nm][met] - point[reference][met], 6),
                    "median": round(float(np.median(diffs)), 6),
                    "lo": round(float(np.percentile(diffs, 2.5)), 6),
                    "hi": round(float(np.percentile(diffs, 97.5)), 6),
                    "n_boot": int(len(diffs)),
                    "primary": bool(met == "detection_rate_detectable"
                                    and float(bud) == BUDGET_PRIMARY
                                    and reference == "map_only"
                                    and nm == "xgboost"),
                })
    return rows


# --------------------------------------------- Experiment D helpers
def map_strata_table(dsva, dste, pva, pte, H, center, budget=BUDGET_PRIMARY,
                     bins=((65, 70), (70, 75), (75, 80), (80, 1e9)),
                     silence=SILENCE_PRIMARY):
    """Within-stratum alarm evaluation: restrict decision points to those whose
    current MAP lies in the stratum, re-select the threshold on the adaptation set
    for that stratum (prespecified), evaluate once on held-out data.
    Denominator = events with >=1 within-stratum decision point in the pre-onset window."""
    rows = []
    cur_va = {nm: np.asarray(dsva["X_map"][:, -1], float) for nm in pva}
    cur_te = {nm: np.asarray(dste["X_map"][:, -1], float) for nm in pte}
    for lo, hi in bins:
        label = f"MAP {int(lo)}-{'inf' if hi > 1e8 else int(hi)}"
        for nm in ("xgboost", "map_only"):
            if nm not in pva:
                continue
            sel_va = (cur_va[nm] >= lo) & (cur_va[nm] < hi)
            sel_te = (cur_te[nm] >= lo) & (cur_te[nm] < hi)
            if sel_va.sum() == 0 or sel_te.sum() == 0:
                continue
            pa_va = prepare_cases(_subset(dsva, sel_va), np.asarray(pva[nm], float)[sel_va])
            pa_te = prepare_cases(_subset(dste, sel_te), np.asarray(pte[nm], float)[sel_te])
            thr, m_cal, cap_met = select_threshold_fast(pa_va, budget, silence=silence)
            m_te, _ = evaluate_at(pa_te, thr, silence=silence)
            row = {"center": center, "horizon": H, "model": nm, "budget": float(budget),
                   "stratum": label, "threshold": round(thr, 6),
                   "cap_met_on_adaptation": bool(cap_met),
                   "share_decision_points_eval": round(float(sel_te.mean()), 4)}
            for k, v in m_te.items():
                row[k] = round(float(v), 6) if isinstance(v, (int, float, np.floating)) else v
            rows.append(row)
    return rows


def _subset(ds, mask):
    out = {k: (v[mask] if isinstance(v, np.ndarray) and len(v) == len(mask) else v)
           for k, v in ds.items()}
    return out


def scheme_coverage(ds_strict, ds_ffill, minutes_subset):
    """Coverage comparison between the strict and ffill1 input schemes."""
    return {
        "center_minutes": int(len(minutes_subset)),
        "strict_windows": int(len(ds_strict["y"])),
        "ffill1_windows": int(len(ds_ffill["y"])),
        "extra_windows_ffill1": int(len(ds_ffill["y"]) - len(ds_strict["y"])),
        "strict_cases": int(len(set(ds_strict["case_id"]))),
        "ffill1_cases": int(len(set(ds_ffill["case_id"]))),
        "strict_patients": int(len(set(ds_strict["patient_group_id"]))),
        "ffill1_patients": int(len(set(ds_ffill["patient_group_id"]))),
    }


def confirm2_scores(ds, scores):
    """Two-consecutive-high confirmation: a point can fire only if the immediately
    preceding decision minute (t-1) was also a decision point whose score >= the same
    threshold. Represented threshold-independently as min(score_t, score_{t-1}) for
    consecutive minutes, and -inf where no immediately preceding decision point."""
    scores = np.asarray(scores, float)
    t = np.asarray(ds["t"], int)
    out = np.full(len(scores), -1e9)
    df = pd.DataFrame({"case_id": ds["case_id"], "t": t})
    for _, idx in df.groupby("case_id", sort=False).indices.items():
        idx = np.asarray(idx)
        order = np.argsort(t[idx], kind="mergesort")
        idx = idx[order]
        tt = t[idx]; ss = scores[idx]
        for j in range(1, len(idx)):
            if tt[j] - tt[j - 1] == 1:
                out[idx[j]] = min(ss[j], ss[j - 1])
    return out


# --------------------------------------------- suppression
def suppress_small_cells(out_dir):
    """Mask raw count cells 1..4 (n<5) in returned CSVs; rates/thresholds kept."""
    COUNT_COLS = {"n", "n_pos", "n_alarms", "n_valid_alarms", "n_extra_alarms",
                  "n_events", "n_events_detectable", "n_events_detected",
                  "n_detected_lead_ge_1", "n_detected_lead_ge_2", "n_detected_lead_ge_3",
                  "n_detected_lead_ge_4", "n_detected_lead_ge_5",
                  "n_decision_points", "n_boot", "n_events_detected_at_lead"}
    for f in sorted(Path(out_dir).glob("*.csv")):
        df = pd.read_csv(f)
        changed = False
        for c in df.columns:
            if c in COUNT_COLS and pd.api.types.is_numeric_dtype(df[c]):
                mask = (df[c] > 0) & (df[c] < SUPPRESS_N)
                if mask.any():
                    df[c] = df[c].astype(object)
                    df.loc[mask, c] = f"suppressed(<{SUPPRESS_N})"
                    changed = True
        if changed:
            df.to_csv(f, index=False)
