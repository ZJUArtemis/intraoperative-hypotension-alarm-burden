# -*- coding: utf-8 -*-
"""
events.py | Topic 1 (1015_v1) | Frozen event + risk-set + label logic.

Implements Section 5 of Topic1_1015_Research_Plan_v1 EXACTLY. Center-agnostic:
operates only on the unified minute table (contiguous grid + observed flags).

Decision time t = "this minute has just ended". Observation window = t-19..t.
Prediction target = a NEW event starting within t+1 .. t+H (H in {5,10,15}).

Event (primary): arterial MAP < THRESH sustained for >=MIN_LEN adjacent valid,
non-imputed minute bins. Missingness breaks determinability (cannot bridge a gap,
cannot treat missing as recovery).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskSpec:
    thresh: float = 65.0       # MAP < thresh is a "low" minute
    min_len: int = 2           # sustained minutes to constitute an event
    horizon: int = 5           # predict new event start within t+1..t+H
    history: int = 20          # observation window length (minutes)
    risk_map_min: float = 65.0 # current & prev minute MAP must be >= this to be at risk


def label_event_minutes(map_arr: np.ndarray, observed: np.ndarray, spec: TaskSpec):
    """Return boolean arrays over the full grid:
      is_low[i]        : minute i is a valid, observed MAP < thresh
      event_start[i]   : a NEW event starts at minute i (first low of a run of
                         >= min_len consecutive valid low minutes, where the run is
                         not a continuation of an ongoing event)
      in_event[i]      : minute i is inside an ongoing (already-started) event
    An event ends only after min_len consecutive valid minutes with MAP >= thresh.
    Missing minutes neither continue nor end an event; they make the local state
    undetermined (handled by callers via `observed`).
    """
    n = len(map_arr)
    obs = observed.astype(bool)
    is_low = obs & (map_arr < spec.thresh)
    is_norm = obs & (map_arr >= spec.thresh)

    event_start = np.zeros(n, dtype=bool)
    in_event = np.zeros(n, dtype=bool)

    active = False
    low_run = 0       # consecutive valid low minutes
    norm_run = 0      # consecutive valid normal minutes (for ending)
    pending_start = -1

    for i in range(n):
        if not obs[i]:
            # missing: do not advance either run; event state persists but is
            # non-determinable here. We conservatively keep `active` as-is but
            # cannot count toward low/norm runs.
            low_run = 0
            norm_run = 0
            continue
        if is_low[i]:
            norm_run = 0
            low_run += 1
            if not active:
                if low_run == 1:
                    pending_start = i
                if low_run >= spec.min_len:
                    active = True
                    event_start[pending_start] = True
                    in_event[pending_start:i + 1] = True
            else:
                in_event[i] = True
        else:  # valid normal
            low_run = 0
            if active:
                norm_run += 1
                if norm_run >= spec.min_len:
                    active = False
                    norm_run = 0
            else:
                norm_run = 0
    return is_low, event_start, in_event


def build_windows(map_arr, hr_arr, map_obs, hr_obs, spec: TaskSpec,
                  allow_ffill=False):
    """Yield one sample per eligible decision time t.

    Returns list of dicts: {t, X_map, X_hr, y, evaluable}.
    Eligibility (risk set) and label follow Section 5.2 strictly:
      - history t-19..t fully valid+observed (strict), OR <=1-min forward-fill
        on the INPUT only if allow_ffill (sensitivity scheme). Labels never filled.
      - risk set: minute t and t-1 have real valid MAP >= risk_map_min and not in
        an ongoing event.
      - y=1 if a new event starts in t+1..t+H.
      - determinability of y requires real valid future MAP through t+H+ (min_len-1)
        (so a run starting at t+H can be confirmed). If any required future minute
        is missing/out-of-range/past surgery end -> excluded (not a negative).
    """
    n = len(map_arr)
    H = spec.history
    is_low, event_start, in_event = label_event_minutes(map_arr, map_obs, spec)
    samples = []

    # future minutes needed to confirm an event that STARTS at t+H:
    future_needed = spec.horizon + (spec.min_len - 1)

    for t in range(H - 1, n):
        # --- observation window t-H+1 .. t ---
        w0 = t - H + 1
        if w0 < 0:
            continue
        wm = map_arr[w0:t + 1].copy()
        wh = hr_arr[w0:t + 1].copy()
        om = map_obs[w0:t + 1].astype(bool)
        oh = hr_obs[w0:t + 1].astype(bool)

        if allow_ffill:
            wm, om_ok = _ffill_one(wm, om)
            wh, oh_ok = _ffill_one(wh, oh)
            if not (om_ok and oh_ok):
                continue
        else:
            if not (om.all() and oh.all()):
                continue

        # --- risk set: t and t-1 real valid MAP >= risk_map_min, not in event ---
        if t - 1 < 0:
            continue
        if not (map_obs[t] and map_obs[t - 1]):
            continue
        if not (map_arr[t] >= spec.risk_map_min and map_arr[t - 1] >= spec.risk_map_min):
            continue
        if in_event[t] or in_event[t - 1]:
            continue

        # --- future determinability ---
        fut_end = t + future_needed
        if fut_end >= n:
            continue  # follow-up incomplete / surgery ended -> excluded
        fut_slice = slice(t + 1, fut_end + 1)
        if not map_obs[fut_slice].all():
            continue  # missing future -> not evaluable, excluded (not negative)

        # --- label: new event start within t+1..t+H ---
        y = int(event_start[t + 1:t + spec.horizon + 1].any())
        samples.append({
            "t": t,
            "X_map": wm.astype(np.float32),
            "X_hr": wh.astype(np.float32),
            "y": y,
            "evaluable": True,
        })
    return samples


def _ffill_one(vals, obs):
    """Forward-fill gaps of at most 1 minute on INPUT only. Returns (filled, ok).
    ok=False if any gap longer than 1 minute remains unfilled."""
    vals = vals.copy()
    obs = obs.copy()
    for i in range(len(vals)):
        if not obs[i]:
            if i >= 1 and obs[i - 1]:
                vals[i] = vals[i - 1]
                obs[i] = True  # filled, but mark original-missing handled by caller
            # gap of >1 handled by returning ok=False below
    # after single-step fill, any remaining missing => gap >1
    ok = bool(obs.all())
    return vals, ok
