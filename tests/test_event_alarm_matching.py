# -*- coding: utf-8 -*-
"""Alarm simulation: silencing, one-to-one time-ordered matching, lead time."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common.alarms import simulate_alarms, choose_threshold_for_sensitivity


def test_silencing_suppresses_within_window():
    # probs above threshold every minute 0..20; silence=10 -> fires at 0,10,20
    dt = np.arange(0, 21)
    probs = np.ones(21) * 0.9
    r = simulate_alarms(dt, probs, np.ones(21, bool), event_starts_at_min=[],
                        threshold=0.5, silence=10, match_window=5)
    assert r["n_alarms"] == 3, r["n_alarms"]


def test_one_to_one_matching_and_lead_time():
    # alarm at t=0 only; event starts at t=3 -> matched, lead=3
    dt = np.array([0, 1, 2])
    probs = np.array([0.9, 0.1, 0.1])
    r = simulate_alarms(dt, probs, np.ones(3, bool), event_starts_at_min=[3],
                        threshold=0.5, silence=10, match_window=5)
    assert r["n_valid_alarms"] == 1 and r["lead_time_median"] == 3.0, r


def test_event_outside_window_not_matched():
    # alarm at t=0; event at t=9 (> match_window=5) -> not matched
    dt = np.array([0])
    probs = np.array([0.9])
    r = simulate_alarms(dt, probs, np.ones(1, bool), event_starts_at_min=[9],
                        threshold=0.5, silence=10, match_window=5)
    assert r["n_valid_alarms"] == 0 and r["n_extra_alarms"] == 1, r


def test_threshold_picks_highest_meeting_target():
    y = np.array([0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    out = choose_threshold_for_sensitivity(y, s, target_sens=0.66)
    # sens>=0.66 means >=2/3 positives caught; HIGHEST such threshold is 0.7
    # (scores>=0.7 -> {0.7,0.9} catch 2/3; 0.9 would catch only 1/3 -> too few)
    assert out["target_met"] and abs(out["threshold"] - 0.7) < 1e-9, out


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for fn in fns:
        try:
            fn(); print("PASS", fn.__name__); ok += 1
        except Exception:
            print("FAIL", fn.__name__); traceback.print_exc()
    print(f"\n{ok}/{len(fns)} passed")
    sys.exit(0 if ok == len(fns) else 1)
