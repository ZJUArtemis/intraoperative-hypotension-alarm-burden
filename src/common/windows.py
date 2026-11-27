# -*- coding: utf-8 -*-
"""
windows.py | Topic 1 (1015_v1) | Build model-ready window arrays from a unified
minute table, applying the frozen event/risk-set/label logic per case.

Returns a dict of numpy arrays suitable for all four models and for alarm
simulation (keeps case_id, patient_group_id, decision minute t, label, and the
per-case set of event-start minutes).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .events import TaskSpec, build_windows, label_event_minutes


def build_dataset(minute_df: pd.DataFrame, spec: TaskSpec, allow_ffill=False):
    Xmap, Xhr, y, cids, pids, ts = [], [], [], [], [], []
    event_starts = {}  # case_id -> np.array of event-start minute idx
    for cid, g in minute_df.groupby("case_id", sort=False):
        g = g.sort_values("minute_idx")
        m = g["map"].to_numpy(dtype=float)
        h = g["hr"].to_numpy(dtype=float)
        mo = g["map_observed"].to_numpy()
        ho = g["hr_observed"].to_numpy()
        pid = g["patient_group_id"].iloc[0]

        _, es, _ = label_event_minutes(m, mo, spec)
        event_starts[cid] = np.where(es)[0]

        samples = build_windows(m, h, mo, ho, spec, allow_ffill=allow_ffill)
        for s in samples:
            Xmap.append(s["X_map"]); Xhr.append(s["X_hr"]); y.append(s["y"])
            cids.append(cid); pids.append(pid); ts.append(s["t"])

    if not Xmap:
        return None
    return {
        "X_map": np.stack(Xmap).astype(np.float32),
        "X_hr": np.stack(Xhr).astype(np.float32),
        "y": np.array(y, dtype=np.int64),
        "case_id": np.array(cids, dtype=object),
        "patient_group_id": np.array(pids, dtype=object),
        "t": np.array(ts, dtype=np.int64),
        "event_starts": event_starts,
        "spec": spec,
    }
