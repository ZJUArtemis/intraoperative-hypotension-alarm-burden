# -*- coding: utf-8 -*-
"""
Script: v10_vitaldb_map_stats.py | Topic: 1 | Purpose: fill S2 VitalDB MAP cells.

Computes the VitalDB development-cohort per-minute MAP statistics (mean, SD, median, IQR,
fraction < 65 mmHg among valid minutes) to replace the "—" placeholders in Supplementary
Table S2. Mirrors the MOVER-side definition in signal_quality.csv (statistics over VALID
minutes only, i.e. map_observed == 1). No model, no server, read-only inputs.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

WORK = Path("path/to/topic1_1015_v1_workdir")
RAW_ROOTS = [Path("path/to/vitaldb_open_dataset"),
             Path("path/to/other_physionet_mirror"),
             Path("path/to/other_physionet_mirror")]

def safe_path(p):
    r = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not r.startswith(str(root.resolve())), f"FATAL: write to raw path {root}"
    return Path(p)

def main():
    minutes = pd.read_parquet(WORK / "data/vitaldb_minutes_1015v1.parquet")
    split = pd.read_csv(WORK / "data/vitaldb_split_1015v1.csv")
    # Development cohort = all split assignments (train+val+test are all VitalDB development).
    dev_cases = set(split["case_id"].astype(str))
    m = minutes[minutes["case_id"].astype(str).isin(dev_cases)].copy()
    n_cases = m["case_id"].nunique()
    n_patients = m["patient_group_id"].nunique()

    valid = m[m["map_observed"] == 1]["map"].to_numpy(dtype=float)
    n_grid = len(m)
    n_valid = len(valid)
    out = {
        "cohort": "VitalDB development",
        "n_cases": n_cases,
        "n_patients": n_patients,
        "n_grid_minutes": n_grid,
        "n_valid_minutes": n_valid,
        "valid_fraction": round(n_valid / n_grid, 4),
        "map_mean": round(float(np.mean(valid)), 2),
        "map_sd": round(float(np.std(valid, ddof=0)), 2),
        "map_median": round(float(np.median(valid)), 1),
        "map_q25": round(float(np.percentile(valid, 25)), 1),
        "map_q75": round(float(np.percentile(valid, 75)), 1),
        "frac_below_65_among_valid": round(float(np.mean(valid < 65)), 4),
    }
    outdir = safe_path(WORK / "outputs/integrated")
    outdir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([out])
    df.to_csv(outdir / "v10_vitaldb_map_stats.csv", index=False)
    for k, v in out.items():
        print(f"{k:28s} {v}")
    print(f"\nWROTE {outdir/'v10_vitaldb_map_stats.csv'}")

if __name__ == "__main__":
    main()
