# -*- coding: utf-8 -*-
"""
02_split_and_windows.py | Topic 1 (1015_v1) | MOVER Stage M1b.

Patient-level split: 20% local-calibration, 80% LOCKED external test, seed 42.
Builds windows (frozen task) for both. Calibration set is for recalibration ONLY
(no model selection, no fine-tuning). Reports counts; stops a fit/metric when a
class is absent rather than silently producing it.

Usage: python scripts/02_split_and_windows.py config/paths.yaml
"""
import sys, json, pickle
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from common.events import TaskSpec
from common.windows import build_dataset

CAL_FRAC, SEED = 0.20, 42


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg.get("output_dir", "outputs"))
    proto = yaml.safe_load(open(HERE.parent / "config" / "protocol.yaml"))
    t = proto["task"]
    spec = TaskSpec(thresh=t["thresh"], min_len=t["min_len"], horizon=t["horizon"],
                    history=t["history"], risk_map_min=t["risk_map_min"])

    minutes = pd.read_parquet(out / "mover_minutes.parquet")
    patients = np.array(sorted(minutes["patient_group_id"].unique()))
    rng = np.random.default_rng(SEED)
    patients = patients[rng.permutation(len(patients))]
    n_cal = int(round(CAL_FRAC * len(patients)))
    cal_p = set(patients[:n_cal]); test_p = set(patients[n_cal:])

    cal_min = minutes[minutes.patient_group_id.isin(cal_p)]
    test_min = minutes[minutes.patient_group_id.isin(test_p)]
    ds_cal = build_dataset(cal_min, spec)
    ds_test = build_dataset(test_min, spec)

    summary = {"seed": SEED, "cal_frac": CAL_FRAC,
               "n_patients": int(len(patients)),
               "n_cal_patients": len(cal_p), "n_test_patients": len(test_p)}
    for nm, ds in (("cal", ds_cal), ("test", ds_test)):
        if ds is None:
            summary[nm] = {"n_windows": 0, "estimable": False}
        else:
            summary[nm] = {"n_windows": int(len(ds["y"])),
                           "n_pos": int(ds["y"].sum()),
                           "pos_rate": float(ds["y"].mean()),
                           "n_cases_with_events": int(sum(len(v) > 0 for v in ds["event_starts"].values())),
                           "estimable": bool(0 < ds["y"].sum() < len(ds["y"]))}

    with open(out / "mover_datasets.pkl", "wb") as f:   # PRIVATE
        pickle.dump({"cal": ds_cal, "test": ds_test, "spec": spec.__dict__}, f)
    with open(out / "split_summary_mover.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    if ds_test is None or ds_test["y"].sum() == 0:
        print("WARNING: external test has no positive events -> metrics not estimable")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 02_split_and_windows.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
