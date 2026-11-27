# -*- coding: utf-8 -*-
"""
alarms.py | Topic 1 (1015_v1) | Event-level alarm simulation (plan Section 10).

- per-minute update; prob >= threshold fires; fixed 10-min silencing after a fire.
- no fire when currently hypotensive / in unresolved event / insufficient history /
  no valid input.
- an alarm is valid if a NEW event starts within 5 min after it; one-to-one time-
  ordered matching; extra unmatched alarms = false/extra alarms.
- lead time = first matched alarm -> event start.
"""
from __future__ import annotations
import numpy as np

SILENCE_MIN = 10
MATCH_WINDOW = 5


def simulate_alarms(decision_times, probs, evaluable, event_starts_at_min,
                    threshold, silence=SILENCE_MIN, match_window=MATCH_WINDOW):
    """
    decision_times : array of minute indices t (evaluable decision points only)
    probs          : model probability at each decision time
    evaluable      : bool array (all True expected; kept for interface symmetry)
    event_starts_at_min : set/array of minute indices where NEW events start
    Returns dict of alarm metrics + per-event detection bookkeeping.
    """
    decision_times = np.asarray(decision_times)
    probs = np.asarray(probs)
    order = np.argsort(decision_times)
    decision_times = decision_times[order]; probs = probs[order]
    event_starts = np.sort(np.asarray(sorted(set(int(e) for e in event_starts_at_min))))

    fired_at = []
    last_fire = -10**9
    for t, p in zip(decision_times, probs):
        if p < threshold:
            continue
        if t - last_fire < silence:
            continue
        fired_at.append(int(t)); last_fire = t
    fired_at = np.array(fired_at, dtype=int)

    # one-to-one matching: each alarm matches earliest unmatched event starting in
    # (t, t+match_window]; each event matched once.
    matched_event = set()
    matched_alarm = np.zeros(len(fired_at), dtype=bool)
    lead_times = []
    for ai, t in enumerate(fired_at):
        cand = event_starts[(event_starts > t) & (event_starts <= t + match_window)]
        cand = [e for e in cand if e not in matched_event]
        if cand:
            e = int(min(cand))
            matched_event.add(e); matched_alarm[ai] = True
            lead_times.append(e - t)

    # event detectability: an event is evaluable for detection only if >=1 decision
    # point exists in [start-match_window, start-1]
    dt_set = set(decision_times.tolist())
    detectable_events, detected_events = 0, 0
    for e in event_starts:
        pts = [tt for tt in range(e - match_window, e) if tt in dt_set]
        if pts:
            detectable_events += 1
            if e in matched_event:
                detected_events += 1

    n_alarms = len(fired_at)
    n_valid = int(matched_alarm.sum())
    n_extra = n_alarms - n_valid
    return {
        "threshold": float(threshold),
        "n_decision_points": int(len(decision_times)),
        "n_alarms": int(n_alarms),
        "n_valid_alarms": int(n_valid),
        "n_extra_alarms": int(n_extra),
        "n_events": int(len(event_starts)),
        "n_detectable_events": int(detectable_events),
        "n_detected_events": int(detected_events),
        "event_detection_rate": (detected_events / detectable_events)
                                 if detectable_events else float("nan"),
        "alarm_ppv": (n_valid / n_alarms) if n_alarms else float("nan"),
        "lead_time_median": float(np.median(lead_times)) if lead_times else float("nan"),
        "lead_time_iqr": [float(np.quantile(lead_times, .25)),
                          float(np.quantile(lead_times, .75))] if lead_times else [float("nan")]*2,
    }


def choose_threshold_for_sensitivity(y_true, y_score, target_sens=0.80):
    """Pick the HIGHEST threshold (fewest alarms) achieving >= target window-level
    sensitivity on the calibration/validation set. If unreachable, return the
    threshold giving max achievable sensitivity and flag it (plan L4).

    Vectorized O(n log n): sort scores descending, sweep cumulative true positives.
    At a candidate threshold t we count predictions with score >= t; recall is the
    cumulative share of positives captured as t decreases."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    pos = int(y_true.sum())
    if pos == 0:
        return {"threshold": float(y_score.min()) if len(y_score) else float("nan"),
                "sensitivity": float("nan"), "target_met": False}

    order = np.argsort(-y_score, kind="mergesort")  # stable, descending
    s_sorted = y_score[order]
    tp_cum = np.cumsum(y_true[order])               # TPs captured at score >= each point
    sens_cum = tp_cum / pos
    # collapse ties: a threshold = a distinct score value; use the LAST index of each
    # run of equal scores so recall reflects "all rows with score >= t".
    last_of_run = np.ones(len(s_sorted), dtype=bool)
    last_of_run[:-1] = s_sorted[:-1] != s_sorted[1:]
    cand_scores = s_sorted[last_of_run]
    cand_sens = sens_cum[last_of_run]

    meets = cand_sens >= target_sens
    if meets.any():
        # highest threshold meeting target = the FIRST candidate (scores descending)
        # among those that meet it.
        i = int(np.argmax(meets))  # first True
        return {"threshold": float(cand_scores[i]), "sensitivity": float(cand_sens[i]),
                "target_met": True}
    # fallback: max achievable sensitivity = lowest threshold (last candidate)
    return {"threshold": float(cand_scores[-1]), "sensitivity": float(cand_sens[-1]),
            "target_met": False}
