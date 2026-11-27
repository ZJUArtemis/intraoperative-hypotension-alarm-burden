# -*- coding: utf-8 -*-
"""
alarm_eval.py | Topic 1 (1015_v1) | BSPC fixed-alarm-budget evaluation.

Superset of alarms.simulate_alarms. The frozen KJA alarm rule is unchanged (fire
when score >= threshold; fixed 10-min silence; one-to-one time-ordered event
matching within a 5-min window). This module only REPORTS MORE about the same
simulation, as BSPC requires:

  * TWO denominators reported separately:
      - detection among ALARM-ELIGIBLE events (>=1 decision point in
        [start-match_window, start-1])  -> legacy "event_detection_rate"
      - coverage of ALL events (events with no eligible decision point stay in the
        denominator and can never be detected by construction)
  * lead-time-conditioned detection: events detected with lead >= k minutes for
    k in {1,2,3,4,5}, against BOTH denominators.
  * per-case alarm burden and pooled lead-time distribution.
  * budget-constrained threshold selection on an ADAPTATION set: maximise
    detection of events with lead >= lead_k subject to extra alarms/h <= cap;
    ties -> higher threshold; deterministic fallback when the cap is unreachable.
  * a simple MAP-threshold rule baseline on the same score axis.
  * per-case additive contributions for a patient-clustered bootstrap.

All per-case simulation of a single threshold runs in O(#fired) Python steps, so a
threshold sweep over an adaptation set stays fast.
"""
from __future__ import annotations
import numpy as np

SILENCE_MIN = 10
MATCH_WINDOW = 5
LEAD_KS = (1, 2, 3, 4, 5)

_CUM_KEYS = ("n_decision_points", "n_alarms", "n_valid_alarms", "n_extra_alarms",
             "n_events", "n_events_detectable", "n_events_detected")


def _fire_times(times, scores, threshold, silence):
    """Greedy silence-respecting fire times (vectorized mask + short loop)."""
    if len(times) == 0:
        return np.empty(0, dtype=int)
    mask = scores >= threshold
    if not mask.any():
        return np.empty(0, dtype=int)
    idx = np.flatnonzero(mask)
    tt = times[idx]
    fired = []
    last = -10 ** 9
    for t in tt:
        if t - last < silence:
            continue
        fired.append(int(t))
        last = int(t)
    return np.asarray(fired, dtype=int)


def _simulate_case(times, scores, event_starts, threshold, silence, match_window):
    """Simulate one case. Returns additive counts + this case's lead list."""
    times = np.asarray(times, dtype=int)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(times, kind="mergesort")
    times, scores = times[order], scores[order]
    es = np.sort(np.asarray(sorted(set(int(e) for e in event_starts)), dtype=int))

    fired = _fire_times(times, scores, threshold, silence)

    # one-to-one, time-ordered matching: each alarm claims the earliest unmatched
    # event starting in (t, t+match_window]
    matched_event = {}
    n_valid = 0
    leads = []
    for t in fired:
        j = int(np.searchsorted(es, t + 1, side="left"))
        chosen = None
        while j < len(es) and es[j] <= t + match_window:
            e = int(es[j])
            if e not in matched_event:
                chosen = e
                break
            j += 1
        if chosen is not None:
            matched_event[chosen] = int(t)
            n_valid += 1
            leads.append(chosen - int(t))

    dt_set = set(times.tolist())
    n_detectable = 0
    for e in es:
        if any((e - mm) in dt_set for mm in range(match_window, 0, -1)):
            n_detectable += 1
    n_detected = len(matched_event)

    rec = {
        "n_decision_points": int(len(times)),
        "n_alarms": int(len(fired)),
        "n_valid_alarms": int(n_valid),
        "n_extra_alarms": int(len(fired) - n_valid),
        "n_events": int(len(es)),
        "n_events_detectable": int(n_detectable),
        "n_events_detected": int(n_detected),
        "leads": leads,
    }
    for k in LEAD_KS:
        rec[f"n_detected_lead_ge_{k}"] = int(sum(1 for v in leads if v >= k))
    return rec


def _group_cases(ds):
    import pandas as pd
    df = pd.DataFrame({"case_id": ds["case_id"], "t": ds["t"]})
    return df.groupby("case_id", sort=False).indices


def per_case_contribs(ds, scores, threshold, silence=SILENCE_MIN,
                      match_window=MATCH_WINDOW):
    """dict case_id -> additive contribution record (sums over a case list)."""
    scores = np.asarray(scores, dtype=float)
    t = np.asarray(ds["t"], dtype=int)
    groups = _group_cases(ds)
    contribs = {}
    for cid, idx in groups.items():
        es = ds["event_starts"].get(cid, np.array([], dtype=int))
        contribs[cid] = _simulate_case(t[idx], scores[idx], es, float(threshold),
                                       silence, match_window)
    return contribs


def pool_contribs(case_list, contribs, lead_ks=LEAD_KS):
    """Aggregate a (possibly resampled, possibly repeated) list of case ids."""
    agg = {k: 0 for k in _CUM_KEYS}
    keys_lead = [f"n_detected_lead_ge_{k}" for k in lead_ks]
    for k in keys_lead:
        agg[k] = 0
    leads = []
    n_cases = 0
    for cid in case_list:
        c = contribs[cid]
        n_cases += 1
        for k in _CUM_KEYS:
            agg[k] += c[k]
        for k in keys_lead:
            agg[k] += c[k]
        leads.extend(c["leads"])

    hours = agg["n_decision_points"] / 60.0 if agg["n_decision_points"] else float("nan")
    ne, nd = agg["n_events"], agg["n_events_detectable"]
    out = {
        "n_decision_points": agg["n_decision_points"],
        "evaluable_hours": float(hours),
        "n_alarms": agg["n_alarms"],
        "n_valid_alarms": agg["n_valid_alarms"],
        "n_extra_alarms": agg["n_extra_alarms"],
        "extra_alarms_per_hour": (agg["n_extra_alarms"] / hours) if hours == hours and hours else float("nan"),
        "alarm_ppv": (agg["n_valid_alarms"] / agg["n_alarms"]) if agg["n_alarms"] else float("nan"),
        "alarms_per_case": (agg["n_alarms"] / n_cases) if n_cases else float("nan"),
        "n_events": ne,
        "n_events_detectable": nd,
        "n_events_detected": agg["n_events_detected"],
        "detection_rate_detectable": (agg["n_events_detected"] / nd) if nd else float("nan"),
        "coverage_all_events": (agg["n_events_detected"] / ne) if ne else float("nan"),
        "lead_time_median": float(np.median(leads)) if leads else float("nan"),
        "lead_time_p25": float(np.quantile(leads, .25)) if leads else float("nan"),
        "lead_time_p75": float(np.quantile(leads, .75)) if leads else float("nan"),
    }
    for k in lead_ks:
        c = agg[f"n_detected_lead_ge_{k}"]
        out[f"n_detected_lead_ge_{k}"] = c
        out[f"rate_lead_ge_{k}_detectable"] = (c / nd) if nd else float("nan")
        out[f"rate_lead_ge_{k}_all_events"] = (c / ne) if ne else float("nan")
    return out


def alarm_metrics(ds, scores, threshold, silence=SILENCE_MIN,
                  match_window=MATCH_WINDOW, lead_ks=LEAD_KS):
    """Pooled metrics over the whole dataset at one threshold."""
    contribs = per_case_contribs(ds, scores, threshold, silence, match_window)
    m = pool_contribs(list(contribs.keys()), contribs, lead_ks=lead_ks)
    m["threshold"] = float(threshold)
    return m


def select_threshold_under_budget(ds, scores, cap_extra_per_hour,
                                  lead_k=3, target="all_events",
                                  silence=SILENCE_MIN, match_window=MATCH_WINDOW,
                                  n_candidates=120):
    """PRESPECIFIED objective evaluated on an ADAPTATION set only.

    Among thresholds whose extra alarms/h <= cap, pick the one maximising
    rate of events detected with lead >= lead_k (against `target` denominator),
    breaking ties toward the higher threshold (fewer alarms). If no candidate
    meets the cap, fall back to the highest threshold and flag cap_met=False.
    """
    s = np.asarray(scores, dtype=float)
    ud = np.unique(s)
    if len(ud) > n_candidates:
        # equal-mass grid over the observed score distribution
        qs = np.quantile(s, np.linspace(0, 1, n_candidates))
        cand = np.unique(qs)
    else:
        cand = ud

    groups = _group_cases(ds)
    t = np.asarray(ds["t"], dtype=int)
    case_idx = {cid: np.asarray(idx) for cid, idx in groups.items()}
    all_cases = list(case_idx.keys())

    def metrics_at(thr):
        contribs = {}
        for cid, idx in case_idx.items():
            es = ds["event_starts"].get(cid, np.array([], dtype=int))
            contribs[cid] = _simulate_case(t[idx], s[idx], es, float(thr),
                                           silence, match_window)
        m = pool_contribs(all_cases, contribs)
        m["threshold"] = float(thr)
        return m, contribs

    key_name = f"rate_lead_ge_{lead_k}_{target}"
    best_key, best_thr, best_m, best_contribs = None, None, None, None
    for thr in cand:
        m, contribs = metrics_at(thr)
        eah = m["extra_alarms_per_hour"]
        if eah == eah and eah <= cap_extra_per_hour:
            key = (m[key_name] if m[key_name] == m[key_name] else -1.0, float(thr))
            if best_key is None or key > best_key:
                best_key, best_thr, best_m, best_contribs = key, float(thr), m, contribs
    if best_key is None:
        thr = float(np.max(cand))
        m, contribs = metrics_at(thr)
        return thr, m, contribs, False
    return best_thr, best_m, best_contribs, True


def map_rule_scores(ds):
    """MAP-threshold rule on a comparable score axis: score = -current MAP, so
    firing at score >= s equals MAP <= -s. No model, no training."""
    return -np.asarray(ds["X_map"][:, -1], dtype=float)


def refit_case_contribs(ds, scores, threshold, silence=SILENCE_MIN,
                        match_window=MATCH_WINDOW):
    """Alias kept for readability at call sites."""
    return per_case_contribs(ds, scores, threshold, silence, match_window)
