# -*- coding: utf-8 -*-
"""
L2_split_and_freeze.py | Topic 1 (1015_v1) | Patient-level 70/15/15 split, frozen
and hashed. Stage L2. Split by patient_group_id (NOT case) to prevent leakage.
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
DATA = HERE.parent / "data"
AUDIT = HERE.parent / "outputs" / "audit"
AUDIT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))

SEED = 42
TRAIN, VAL = 0.70, 0.15


def main():
    cases = pd.read_csv(DATA / "vitaldb_cases_1015v1.csv", dtype={"case_id": str, "patient_group_id": str})
    patients = np.array(sorted(cases["patient_group_id"].unique()))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(patients))
    patients = patients[perm]
    n = len(patients)
    n_tr = int(round(TRAIN * n)); n_va = int(round(VAL * n))
    split = {}
    for p in patients[:n_tr]:
        split[p] = "train"
    for p in patients[n_tr:n_tr + n_va]:
        split[p] = "val"
    for p in patients[n_tr + n_va:]:
        split[p] = "test"

    cases["split"] = cases["patient_group_id"].map(split)
    # sanity: no patient in >1 split (guaranteed by construction, verify anyway)
    chk = cases.groupby("patient_group_id")["split"].nunique()
    assert (chk == 1).all(), "patient appears in multiple splits!"

    out = DATA / "vitaldb_split_1015v1.csv"
    cases[["case_id", "patient_group_id", "split"]].to_csv(out, index=False)

    def sha(p):
        h = hashlib.sha256(open(p, "rb").read()).hexdigest(); return h

    summary = {
        "seed": SEED, "n_patients": int(n),
        "n_patients_split": {k: int((cases.drop_duplicates('patient_group_id')['split'] == k).sum())
                              for k in ("train", "val", "test")},
        "n_cases_split": {k: int((cases["split"] == k).sum()) for k in ("train", "val", "test")},
        "split_file": str(out), "sha256": sha(out),
    }
    with open(AUDIT / "L2_split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
