# -*- coding: utf-8 -*-
"""
adapters/vitaldb.py | Topic 1 (1015_v1) | VitalDB -> unified minute/case tables.

MAP := Solar8000/ART_MBP (numeric invasive MAP), aggregated as LAST valid value
within each 1-min bin (matches MOVER Phase0c "last record per minute").
HR  := Solar8000/HR, same aggregation.

Grid is EXPLICIT: minute 0..duration-1 over the valid intra-op window; missing
minutes are KEPT as rows with observed=0 (never dropped/compressed).

Patient id = clinical_data.subjectid (leak-free splitting; 237 subjects multi-case).
Intra-op window = [opstart, opend] (seconds, relative to case start) when valid,
else [anestart, aneend]. Only in-window minutes are emitted.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

VITALDB_ROOT = Path("path/to/vitaldb_open_dataset")
MAP_TRACK = "Solar8000/ART_MBP"
HR_TRACK = "Solar8000/HR"

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.quality import gate_map, gate_hr


def parse_age(a):
    """VitalDB censors ages >=90 as the string '>89'. Map it to 90 rather than
    dropping (otherwise the oldest patients vanish from the age>=65 subgroup)."""
    if pd.isna(a):
        return np.nan
    s = str(a).strip()
    if s.startswith(">"):
        try:
            return float(s[1:]) + 1.0
        except ValueError:
            return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def load_clinical(root: Path = VITALDB_ROOT) -> pd.DataFrame:
    cd = pd.read_csv(root / "clinical_data.csv")
    return cd


def _intraop_window_sec(row) -> tuple[float, float] | None:
    """Return (start_sec, end_sec) relative to case start, preferring op window."""
    for a, b in (("opstart", "opend"), ("anestart", "aneend")):
        s, e = row.get(a), row.get(b)
        if pd.notna(s) and pd.notna(e) and e > s:
            return float(max(s, 0.0)), float(e)
    return None


def _bin_last(times_sec, vals, start_sec, end_sec):
    """Last valid value per integer-minute bin over [start,end). Returns arrays on
    the explicit grid 0..n_min-1 (NaN where no valid sample)."""
    n_min = int(np.floor((end_sec - start_sec) / 60.0))
    out = np.full(n_min, np.nan)
    if len(times_sec) == 0:
        return out
    rel = (np.asarray(times_sec, dtype=float) - start_sec)
    minute = np.floor(rel / 60.0).astype(int)
    valid = (minute >= 0) & (minute < n_min) & np.isfinite(vals)
    minute = minute[valid]; v = np.asarray(vals, dtype=float)[valid]
    # last value wins: iterate in time order (times already sorted from vital_recs)
    for mi, val in zip(minute, v):
        out[mi] = val
    return out


def build_case(caseid: int, clinical_row, root: Path = VITALDB_ROOT):
    """Return (minute_df, case_dict) for one case, or (None, None) if unusable."""
    import vitaldb
    win = _intraop_window_sec(clinical_row)
    if win is None:
        return None, None
    start_sec, end_sec = win

    recs = vitaldb.vital_recs(str(root / "vital_files" / f"{caseid:04d}.vital"),
                              [MAP_TRACK, HR_TRACK], interval=1, return_timestamp=True)
    a = np.asarray(recs, dtype=float)
    if a.size == 0:
        return None, None
    t = a[:, 0] - a[0, 0]           # rebase to first-sample = 0
    raw_map, raw_hr = a[:, 1], a[:, 2]

    map_grid = _bin_last(t, raw_map, start_sec, end_sec)
    hr_grid = _bin_last(t, raw_hr, start_sec, end_sec)
    n_min = len(map_grid)
    if n_min < 1:
        return None, None

    map_c, map_obs = gate_map(map_grid)
    hr_c, hr_obs = gate_hr(hr_grid)

    sid = clinical_row.get("subjectid")
    pid = f"S{int(sid)}" if pd.notna(sid) else f"C{caseid}"

    mdf = pd.DataFrame({
        "case_id": str(caseid),
        "patient_group_id": pid,
        "minute_idx": np.arange(n_min, dtype=np.int64),
        "map": map_c, "hr": hr_c,
        "map_observed": map_obs, "hr_observed": hr_obs,
    })

    sex = clinical_row.get("sex")
    sex_male = 1.0 if str(sex).upper() == "M" else (0.0 if str(sex).upper() == "F" else np.nan)
    ane = str(clinical_row.get("ane_type", "")).lower()
    gen = 1.0 if "general" in ane else (0.0 if ane and ane != "nan" else np.nan)
    optype = str(clinical_row.get("optype", "")).lower()
    opname = str(clinical_row.get("opname", "")).lower()
    cardiac = 1.0 if ("cardiac" in optype or "aortic" in opname or "cardiopulmonary bypass" in opname
                      or "cabg" in opname or "valve" in opname) else 0.0

    cdict = {
        "case_id": str(caseid), "patient_group_id": pid,
        "age": parse_age(clinical_row.get("age")),
        "sex_male": sex_male,
        "asa": float(str(clinical_row.get("asa")).replace("ASA ", "").strip())
               if pd.notna(clinical_row.get("asa")) and str(clinical_row.get("asa"))[0:1].isdigit()
               else np.nan,
        "duration_min": float(n_min),
        "general_anesthesia": gen,
        "cardiac_or_cpb": cardiac,
    }
    return mdf, cdict
