# -*- coding: utf-8 -*-
"""
schema.py | Topic 1 (1015_v1) | Unified minute-table + case-table schema.

Both the VitalDB adapter (local) and the MOVER adapter (server) must emit tables
that validate against these schemas, so every downstream module (windows, events,
models) is center-agnostic.
"""
from __future__ import annotations
import pandas as pd

# ---- Unified per-minute signal table ----
# One row per (case, minute) on an EXPLICIT, GAP-FREE integer minute grid.
MINUTE_COLUMNS = {
    "case_id": "object",          # string case id, unique within a center
    "patient_group_id": "object", # subject/patient id for leak-free splitting
    "minute_idx": "int64",        # 0..duration-1, contiguous, NO gaps
    "map": "float64",             # mmHg, NaN where not observed
    "hr": "float64",              # bpm, NaN where not observed
    "map_observed": "int64",      # 1 if map is a real valid reading, else 0
    "hr_observed": "int64",       # 1 if hr is a real valid reading, else 0
}

# ---- Case / covariate table ----
CASE_COLUMNS = {
    "case_id": "object",
    "patient_group_id": "object",
    "age": "float64",
    "sex_male": "float64",        # 1 male, 0 female, NaN unknown
    "asa": "float64",             # NaN unknown
    "duration_min": "float64",
    "general_anesthesia": "float64",
    "cardiac_or_cpb": "float64",  # 1 cardiac/CPB, 0 not, NaN unknown
}


def validate_minute_table(df: pd.DataFrame, center: str = "?") -> None:
    missing = [c for c in MINUTE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"[{center}] minute table missing columns: {missing}")
    # grid integrity: per case, minute_idx must be 0..n-1 contiguous
    for cid, g in df.groupby("case_id"):
        idx = g["minute_idx"].to_numpy()
        if idx[0] != 0 or (idx[1:] - idx[:-1] != 1).any() or len(set(idx)) != len(idx):
            raise ValueError(
                f"[{center}] case {cid}: minute_idx is not a contiguous 0-based grid")
    # observed flags consistent with NaN
    for sig in ("map", "hr"):
        obs = df[f"{sig}_observed"].astype(bool)
        if df.loc[~obs, sig].notna().any():
            raise ValueError(f"[{center}] {sig}: value present where {sig}_observed==0")
        if df.loc[obs, sig].isna().any():
            raise ValueError(f"[{center}] {sig}: NaN present where {sig}_observed==1")


def validate_case_table(df: pd.DataFrame, center: str = "?") -> None:
    missing = [c for c in CASE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"[{center}] case table missing columns: {missing}")
    if df["case_id"].duplicated().any():
        raise ValueError(f"[{center}] duplicate case_id in case table")
