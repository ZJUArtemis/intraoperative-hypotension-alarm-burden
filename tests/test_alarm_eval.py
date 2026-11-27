# -*- coding: utf-8 -*-
"""
test_alarm_eval.py | Topic 1 (1015_v1) | BSPC alarm-evaluation unit tests.

1. Parity: alarm_eval reproduces the frozen alarms.simulate_alarms counts exactly
   on random cases (same rule, more reporting).
2. Two denominators: an event with no eligible decision point is counted in
   `n_events` but not `n_events_detectable`.
3. Lead>=k accounting.
4. Event inside the silence window after a prior alarm is not detected.
5. Budget selection returns a threshold meeting the cap on the adaptation set,
   and falls back (cap_met=False) when the cap cannot be met.
6. Label unit tests for events.label_event_minutes / build_windows (BSPC §3).
"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from common.alarms import simulate_alarms
from common import alarm_eval as AE
from common.events import TaskSpec, label_event_minutes, build_windows


def _rand_case(rng, n=200):
    t = np.arange(20, n)
    s = rng.random(len(t))
    es = np.sort(rng.choice(np.arange(25, n - 5), size=6, replace=False))
    return t, s, es


def test_parity_with_frozen_rule():
    rng = np.random.default_rng(0)
    for _ in range(50):
        t, s, es = _rand_case(rng)
        thr = float(rng.uniform(0.3, 0.9))
        old = simulate_alarms(t, s, np.ones(len(t), bool), es, thr)
        new = AE._simulate_case(t, s, es, thr, AE.SILENCE_MIN, AE.MATCH_WINDOW)
        assert old["n_alarms"] == new["n_alarms"]
        assert old["n_valid_alarms"] == new["n_valid_alarms"]
        assert old["n_extra_alarms"] == new["n_extra_alarms"]
        assert old["n_detectable_events"] == new["n_events_detectable"]
        assert old["n_detected_events"] == new["n_events_detected"]
        assert old["n_events"] == new["n_events"]
        if new["leads"]:
            assert abs(old["lead_time_median"] - float(np.median(new["leads"]))) < 1e-9


def test_two_denominators():
    # decision points 20..40 only; events at 30 (eligible) and 100 (no points before)
    t = np.arange(20, 41)
    s = np.zeros(len(t)); s[t == 27] = 1.0
    r = AE._simulate_case(t, s, [30, 100], 0.5, 10, 5)
    assert r["n_events"] == 2
    assert r["n_events_detectable"] == 1
    assert r["n_events_detected"] == 1
    assert r["leads"] == [3]
    assert r["n_detected_lead_ge_3"] == 1 and r["n_detected_lead_ge_4"] == 0


def test_silence_blocks_detection():
    # alarm at 25 (no event), event at 33: silence until 35 -> cannot fire at 28..32
    t = np.arange(20, 50)
    s = np.zeros(len(t)); s[t == 25] = 1.0; s[t == 30] = 1.0
    r = AE._simulate_case(t, s, [33], 0.5, 10, 5)
    assert r["n_alarms"] == 1  # second fire suppressed by silence
    assert r["n_events_detected"] == 0 and r["n_events_detectable"] == 1


def test_one_to_one_matching():
    # one alarm at 25, two events at 27 and 29: only the earliest is matched
    t = np.arange(20, 50)
    s = np.zeros(len(t)); s[t == 25] = 1.0
    r = AE._simulate_case(t, s, [27, 29], 0.5, 10, 5)
    assert r["n_valid_alarms"] == 1 and r["n_events_detected"] == 1
    assert r["leads"] == [2]


def _toy_ds(rng, n_cases=12, n=240):
    X_map, X_hr, y, cids, pids, ts = [], [], [], [], [], []
    es_all = {}
    for c in range(n_cases):
        t = np.arange(20, n)
        es = np.sort(rng.choice(np.arange(25, n - 5), size=5, replace=False))
        es_all[f"c{c}"] = es
        for tt in t:
            X_map.append(np.full(20, 80.0)); X_hr.append(np.full(20, 70.0))
            y.append(0); cids.append(f"c{c}"); pids.append(f"p{c // 2}"); ts.append(tt)
    return {"X_map": np.array(X_map, np.float32), "X_hr": np.array(X_hr, np.float32),
            "y": np.array(y), "case_id": np.array(cids, object),
            "patient_group_id": np.array(pids, object), "t": np.array(ts),
            "event_starts": es_all}


def test_budget_selection_meets_cap_or_flags():
    rng = np.random.default_rng(1)
    ds = _toy_ds(rng)
    s = rng.random(len(ds["t"]))
    thr, m, contribs, ok = AE.select_threshold_under_budget(ds, s, cap_extra_per_hour=1.0)
    assert ok is True
    assert m["extra_alarms_per_hour"] <= 1.0 + 1e-12
    # pooled from contribs equals metrics
    m2 = AE.pool_contribs(list(contribs.keys()), contribs)
    assert m2["n_alarms"] == m["n_alarms"]
    # impossible cap (negative) -> fallback flagged
    thr2, m2, _, ok2 = AE.select_threshold_under_budget(ds, s, cap_extra_per_hour=-1.0)
    assert ok2 is False and thr2 == float(np.max(np.unique(np.quantile(s, np.linspace(0, 1, 120)))))


def test_alarm_metrics_equals_pool():
    rng = np.random.default_rng(2)
    ds = _toy_ds(rng)
    s = rng.random(len(ds["t"]))
    m = AE.alarm_metrics(ds, s, 0.7)
    c = AE.per_case_contribs(ds, s, 0.7)
    p = AE.pool_contribs(list(c.keys()), c)
    for k in ("n_alarms", "n_events", "n_events_detectable", "n_events_detected"):
        assert m[k] == p[k]


# ---------------- label logic (BSPC §3 label unit tests) ----------------
def test_event_requires_two_consecutive_low_minutes():
    spec = TaskSpec()
    m = np.array([80, 80, 60, 80, 80, 60, 60, 80, 80, 80.0])
    o = np.ones(len(m), int)
    _, es, in_ev = label_event_minutes(m, o, spec)
    assert es.sum() == 1 and es[5]            # single low minute at 2 is NOT an event
    assert in_ev[5] and in_ev[6]


def test_missing_minute_breaks_event_determinability():
    spec = TaskSpec()
    m = np.array([80, 80, 60, np.nan, 60, 80, 80, 80, 80, 80.0])
    o = (~np.isnan(m)).astype(int)
    _, es, _ = label_event_minutes(m, o, spec)
    assert es.sum() == 0                       # gap cannot be bridged


def test_window_dropped_when_future_label_missing():
    spec = TaskSpec(history=3, horizon=2, min_len=2)
    n = 12
    m = np.full(n, 80.0); o = np.ones(n, int)
    o[8] = 0; m[8] = np.nan                    # missing inside the label span of some t
    samples = build_windows(m, m.copy(), o, o, spec)
    ts = [s["t"] for s in samples]
    # t whose future span t+1..t+H+(min_len-1)=t+3 includes minute 8 must be dropped: t in 5,6,7
    assert all(tt not in (5, 6, 7) for tt in ts)
    assert 8 not in ts                         # t=8 itself not observed


def test_risk_set_excludes_in_event_and_low_current_map():
    spec = TaskSpec(history=3, horizon=2, min_len=2)
    m = np.array([80, 80, 80, 80, 60, 60, 60, 80, 80, 80, 80, 80, 80.0])
    o = np.ones(len(m), int)
    samples = build_windows(m, m.copy(), o, o, spec)
    ts = {s["t"]: s["y"] for s in samples}
    assert 4 not in ts and 5 not in ts and 6 not in ts   # current MAP < 65 / in event
    assert ts.get(2) == 1 and ts.get(3) == 1              # event starts at 4 -> positive for t=2,3


def test_label_positive_only_for_new_event_start_within_horizon():
    spec = TaskSpec(history=3, horizon=2, min_len=2)
    m = np.array([80] * 6 + [60, 60] + [80] * 6, dtype=float)
    o = np.ones(len(m), int)
    samples = build_windows(m, m.copy(), o, o, spec)
    ts = {s["t"]: s["y"] for s in samples}
    assert ts[4] == 1 and ts[5] == 1           # event start at 6 within t+1..t+2
    assert ts[3] == 0                          # start at 6 is beyond t+2 for t=3


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
