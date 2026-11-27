# -*- coding: utf-8 -*-
"""
07_sensitivity.py | Topic 1 (1015_v1) | MOVER Stage M4c: subgroups + risk-set
sensitivity on the frozen predictions.

Subgroups (plan S11, "必做"): age<65/>=65, ASA<3/>=3/unknown, sex.
Risk-set sensitivity: restrict decision points to current MAP>=70 and >=75.
(Full alternative-horizon / alternative-label tasks require their OWN frozen
models + predictions; those are produced by re-running 02-06 with the alternate
protocol task and are referenced here, not recomputed from a single model.)

Writes subgroups.csv (returnable). Operates on prediction files + case covariates.

Usage: python scripts/07_sensitivity.py config/paths.yaml
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from common import metrics as M
from common.bootstrap import make_patient_resamples, bootstrap_ci

N_BOOT = 1000


def subgroup_eval(df, mask, pcol, label):
    sub = df[mask]
    base = M.discrimination(sub["y"], sub[pcol])
    row = {"subgroup": label, "n_windows": int(len(sub)),
           "n_patients": int(sub["patient_group_id"].nunique()),
           "n_pos": int(sub["y"].sum())}
    if not base["estimable"] or len(sub) == 0:
        row.update({"auroc": np.nan, "ap": np.nan, "estimable": False}); return row
    rs = make_patient_resamples(sub["patient_group_id"].to_numpy(), N_BOOT, seed=42)
    y = sub["y"].to_numpy(); p = sub[pcol].to_numpy()
    med, lo, hi, nv, nf = bootstrap_ci(lambda idx: M.discrimination(y[idx], p[idx]).get("auroc"), rs)
    row.update({"auroc": base["auroc"], "ap": base["ap"], "auroc_lo": lo, "auroc_hi": hi,
                "estimable": True})
    return row


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg.get("output_dir", "outputs"))
    test = pd.read_parquet(out / "predictions_test_recal.parquet")
    cases = pd.read_csv(out / "mover_cases.csv", dtype={"case_id": str})
    cmap = cases.set_index("case_id")
    test = test.copy()
    test["age"] = test["case_id"].map(cmap["age"])
    test["asa"] = test["case_id"].map(cmap["asa"])
    test["sex_male"] = test["case_id"].map(cmap["sex_male"])
    # primary model for subgroups = sequence Z if present else xgboost Z
    pcol = next((f"p_{m}_Z" for m in ("sequence", "xgboost", "trend_lr", "map_only")
                 if f"p_{m}_Z" in test.columns), None)
    if pcol is None:
        print("no model columns; abort"); sys.exit(1)

    rows = [subgroup_eval(test, pd.Series(True, index=test.index), pcol, "all")]
    rows.append(subgroup_eval(test, test["age"] < 65, pcol, "age<65"))
    rows.append(subgroup_eval(test, test["age"] >= 65, pcol, "age>=65"))
    rows.append(subgroup_eval(test, test["asa"] < 3, pcol, "ASA<3"))
    rows.append(subgroup_eval(test, test["asa"] >= 3, pcol, "ASA>=3"))
    rows.append(subgroup_eval(test, test["asa"].isna(), pcol, "ASA unknown"))
    rows.append(subgroup_eval(test, test["sex_male"] == 1, pcol, "male"))
    rows.append(subgroup_eval(test, test["sex_male"] == 0, pcol, "female"))

    # risk-set sensitivity: current MAP of window (= last obs MAP) >=70, >=75
    # requires the window's current MAP; recover from datasets pkl
    import pickle
    ds = pickle.load(open(out / "mover_datasets.pkl", "rb"))["test"]
    cur_map = ds["X_map"][:, -1]
    # align by order (datasets built in same order as predictions)
    if len(cur_map) == len(test):
        test["_cur_map"] = cur_map
        rows.append(subgroup_eval(test, test["_cur_map"] >= 70, pcol, "risk_MAP>=70"))
        rows.append(subgroup_eval(test, test["_cur_map"] >= 75, pcol, "risk_MAP>=75"))
    else:
        print("WARN: prediction/dataset length mismatch; skipping risk-set sensitivity")

    pd.DataFrame(rows).to_csv(out / "subgroups.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 07_sensitivity.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
