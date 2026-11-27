# -*- coding: utf-8 -*-
"""
01_prepare_mover.py | Topic 1 (1015_v1) | MOVER Stage M1a: build unified minute +
case tables from the MOVER bundle, applying the SAME cohort gate as VitalDB L1.

Usage: python scripts/01_prepare_mover.py config/paths.yaml
Outputs (PRIVATE, stay on server): outputs/mover_minutes.parquet, mover_cases.csv,
plus outputs/cohort_flow_mover.csv (summary, returnable).
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from adapters.mover import build_unified
from common.schema import validate_minute_table, validate_case_table

MIN_AGE, MIN_DURATION = 18, 60


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg.get("output_dir", "outputs")); out.mkdir(parents=True, exist_ok=True)
    minutes, cases = build_unified(cfg["mover"]["signal_minutes"], cfg["mover"]["case_covariates"])
    if minutes.empty:
        print("no minutes built; abort"); sys.exit(1)

    # cohort gate (ordered, counted)
    flow = {"n_cases_raw": int(cases["case_id"].nunique())}
    keep = []
    obs_per_case = minutes.groupby("case_id")["map_observed"].sum()
    reasons = {"excl_age": 0, "excl_short": 0, "excl_nonGA": 0, "excl_no_art_map": 0, "excl_unknown_age": 0, "excl_unknown_GA": 0, "excl_unknown_duration": 0}
    for _, r in cases.iterrows():
        cid = r["case_id"]
        if pd.isna(r["age"]):
            reasons["excl_unknown_age"] += 1; continue
        if r["age"] < MIN_AGE:
            reasons["excl_age"] += 1; continue
        if pd.isna(r["general_anesthesia"]):
            reasons["excl_unknown_GA"] += 1; continue
        if r["general_anesthesia"] != 1:
            reasons["excl_nonGA"] += 1; continue
        if pd.isna(r["duration_min"]):
            reasons["excl_unknown_duration"] += 1; continue
        if r["duration_min"] < MIN_DURATION:
            reasons["excl_short"] += 1; continue
        if obs_per_case.get(cid, 0) < 1:
            reasons["excl_no_art_map"] += 1; continue
        keep.append(cid)
    flow["excluded"] = reasons
    flow["n_final_cases"] = len(keep)

    minutes = minutes[minutes["case_id"].isin(keep)].reset_index(drop=True)
    cases = cases[cases["case_id"].isin(keep)].reset_index(drop=True)
    flow["n_final_patients"] = int(cases["patient_group_id"].nunique())

    validate_minute_table(minutes, "MOVER")
    validate_case_table(cases, "MOVER")
    minutes.to_parquet(out / "mover_minutes.parquet", index=False)   # PRIVATE
    cases.to_csv(out / "mover_cases.csv", index=False)               # PRIVATE
    pd.DataFrame([{"step": k, "value": json.dumps(v) if isinstance(v, dict) else v}
                  for k, v in flow.items()]).to_csv(out / "cohort_flow_mover.csv", index=False)
    print(json.dumps(flow, indent=2))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 01_prepare_mover.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
