# -*- coding: utf-8 -*-
"""Boundary unit tests for frozen event/label/window logic (plan Section 5.2)."""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.events import TaskSpec, label_event_minutes, build_windows


def _obs(n): return np.ones(n, dtype=int)


def test_event_requires_two_sustained_minutes():
    spec = TaskSpec()
    m = np.array([80, 80, 64, 80, 64, 64, 80, 80], dtype=float)  # single low vs run
    is_low, es, ie = label_event_minutes(m, _obs(len(m)), spec)
    assert es[2] == False, "single low minute must not start an event"
    assert es[4] == True, "two sustained lows start an event at first low"
    assert ie[4] and ie[5]


def test_brief_recovery_does_not_split_event():
    spec = TaskSpec()
    # low,low (event), one normal (not enough to end), low again -> still same event
    m = np.array([80, 64, 64, 80, 64, 64, 80, 80], dtype=float)
    is_low, es, ie = label_event_minutes(m, _obs(len(m)), spec)
    assert es[1] == True
    assert es[4] == False, "single normal minute (<min_len) must not end+restart event"


def test_missing_breaks_determinability():
    spec = TaskSpec()
    m = np.array([80, 64, np.nan, 64, 80, 80], dtype=float)
    obs = np.array([1, 1, 0, 1, 1, 1], dtype=int)
    is_low, es, ie = label_event_minutes(m, obs, spec)
    # cannot bridge across the missing minute into a 2-min run
    assert es[1] == False


def test_window_excludes_incomplete_future():
    spec = TaskSpec(history=3)  # short history for test
    n = 10
    m = np.full(n, 80.0); obs = _obs(n)
    s = build_windows(m, m, obs, obs, spec, allow_ffill=False)
    # last decision times near the end must be excluded for incomplete future
    ts = [d["t"] for d in s]
    assert max(ts) <= n - 1 - (spec.horizon + spec.min_len - 1)


def test_label_positive_when_event_in_horizon():
    spec = TaskSpec(history=3)
    # normal history, then event starts within horizon
    m = np.array([80, 80, 80, 80, 80, 64, 64, 80, 80, 80, 80, 80, 80], dtype=float)
    obs = _obs(len(m))
    s = build_windows(m, m, obs, obs, spec, allow_ffill=False)
    # decision time t=4 (0-based), event starts at idx5 within t+1..t+5
    d = [x for x in s if x["t"] == 4]
    assert d and d[0]["y"] == 1


def test_event_starting_at_last_horizon_minute_is_positive():
    """Reviewer v5 P0-1 boundary: event begins at t+H and is only CONFIRMED at
    t+H+1. Must be labelled positive, and the confirmation minute (outside the
    t+1..t+H horizon) must be available for determinability."""
    spec = TaskSpec(history=3, horizon=5, min_len=2)
    # idx: 0..  decision t will be at 2 (history 3 => window 0..2 all normal)
    #            t+1..t+5 = idx 3..7 ; event starts at idx7 (= t+5), confirmed idx8 (= t+6)
    m = np.array([80, 80, 80, 80, 80, 80, 80, 62, 61, 80, 80], dtype=float)
    obs = _obs(len(m))
    s = build_windows(m, m, obs, obs, spec, allow_ffill=False)
    d = [x for x in s if x["t"] == 2]
    assert d, "decision time t=2 should be eligible"
    assert d[0]["y"] == 1, "event starting at t+H (confirmed at t+H+1) must be positive"


def test_event_at_last_horizon_minute_excluded_if_confirmation_missing():
    """Same onset at t+H, but the confirming minute t+H+1 runs past surgery end:
    the window is NOT evaluable and must be excluded (never forced negative)."""
    spec = TaskSpec(history=3, horizon=5, min_len=2)
    # grid ends right at the onset minute (idx7); no idx8 to confirm -> fut_end >= n
    m = np.array([80, 80, 80, 80, 80, 80, 80, 62], dtype=float)
    obs = _obs(len(m))
    s = build_windows(m, m, obs, obs, spec, allow_ffill=False)
    assert all(x["t"] != 2 for x in s), \
        "window whose confirmation minute is past surgery end must be excluded, not negative"


def test_missing_future_minute_is_not_treated_as_normotensive():
    """A missing future MAP inside the determinability span excludes the window
    rather than silently labelling it negative."""
    spec = TaskSpec(history=3, horizon=5, min_len=2)
    m = np.array([80, 80, 80, 80, np.nan, 80, 80, 80, 80, 80, 80], dtype=float)
    obs = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1], dtype=int)
    s = build_windows(m, m, obs, obs, spec, allow_ffill=False)
    assert all(x["t"] != 2 for x in s), \
        "missing future MAP must exclude the window, not be read as MAP>=65"


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    for fn in fns:
        try:
            fn(); print(f"PASS {fn.__name__}"); passed += 1
        except Exception:
            print(f"FAIL {fn.__name__}"); traceback.print_exc()
    print(f"\n{passed}/{len(fns)} passed")
    sys.exit(0 if passed == len(fns) else 1)
