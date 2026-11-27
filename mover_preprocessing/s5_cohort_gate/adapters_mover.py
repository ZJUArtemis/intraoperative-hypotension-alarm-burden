# -*- coding: utf-8 -*-
"""
adapters/mover.py | Topic 1 (1015_v1) | MOVER -> unified minute/case tables.

Reads the MOVER Phase0c-style bundle (paths from config, NEVER hardcoded server
dirs) and emits tables validating against common.schema, so the SAME downstream
code runs at both centers.

Input (expected columns, verified by M0 preflight on the server):
  signal_minutes: case_idx, min_offset, MAP, HR, SBP, DBP
  case_covariates: case_idx, patient_idx, age, sex_male, asa, duration_min,
                   general_anesthesia, (height_m, weight_kg, icu_* ignored here)

Sentinels (HR=0, SBP/DBP=-25, MAP=NaN, out-of-range) -> missing via quality gates.
min_offset starts at 1 in Phase0c; we re-base to a contiguous 0-based grid PER CASE
and FILL any missing min_offset with observed=0 rows (never drop/compress).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.quality import gate_map, gate_hr


def load_tables(signal_path, cov_path):
    sig = pd.read_parquet(signal_path)
    cov = pd.read_csv(cov_path)
    return sig, cov


def build_unified(signal_path, cov_path):
    """Return (minute_df, case_df) in unified schema."""
    sig, cov = load_tables(signal_path, cov_path)
    cov = cov.set_index("case_idx")

    minute_parts, case_rows = [], []
    for cidx, g in sig.groupby("case_idx"):
        if cidx not in cov.index:
            continue
        g = g.sort_values("min_offset")
        mo = g["min_offset"].to_numpy()
        # contiguous 0-based grid over [min_offset.min(), max]
        lo, hi = int(mo.min()), int(mo.max())
        n = hi - lo + 1
        grid_map = np.full(n, np.nan)
        grid_hr = np.full(n, np.nan)
        pos = (mo - lo).astype(int)
        grid_map[pos] = g["MAP"].to_numpy(dtype=float)
        grid_hr[pos] = g["HR"].to_numpy(dtype=float)

        map_c, map_obs = gate_map(grid_map)
        hr_c, hr_obs = gate_hr(grid_hr)

        row = cov.loc[cidx]
        pid = row.get("patient_idx")
        pid = f"P{int(pid)}" if pd.notna(pid) else f"C{cidx}"

        minute_parts.append(pd.DataFrame({
            "case_id": str(cidx), "patient_group_id": pid,
            "minute_idx": np.arange(n, dtype=np.int64),
            "map": map_c, "hr": hr_c,
            "map_observed": map_obs, "hr_observed": hr_obs,
        }))

        asa = row.get("asa")
        case_rows.append({
            "case_id": str(cidx), "patient_group_id": pid,
            "age": float(row.get("age")) if pd.notna(row.get("age")) else np.nan,
            "sex_male": float(row.get("sex_male")) if pd.notna(row.get("sex_male")) else np.nan,
            "asa": float(asa) if pd.notna(asa) else np.nan,
            "duration_min": float(row.get("duration_min")) if pd.notna(row.get("duration_min")) else np.nan,
            "general_anesthesia": float(row.get("general_anesthesia"))
                                   if pd.notna(row.get("general_anesthesia")) else np.nan,
            "cardiac_or_cpb": np.nan,  # MOVER cardiac flag resolved by preflight if available
        })

    minutes = pd.concat(minute_parts, ignore_index=True) if minute_parts else pd.DataFrame()
    cases = pd.DataFrame(case_rows)
    return minutes, cases
