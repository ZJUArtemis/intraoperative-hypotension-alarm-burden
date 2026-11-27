# -*- coding: utf-8 -*-
"""
04_fit_recalibration.py | Topic 1 (1015_v1) | MOVER Stage M3.

Fit R1 (intercept) and R2 (intercept+slope) on the CAL set, apply to TEST set.
Z = frozen. Degenerate fits flagged. Writes recalibrated test probabilities
(PRIVATE) + calibration_coefficients.csv (returnable summary).

Usage: python scripts/04_fit_recalibration.py config/paths.yaml
"""
import sys, pickle, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from common.calibration import fit_recalibration, apply_recalibration


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg.get("output_dir", "outputs"))
    cal = pd.read_parquet(out / "predictions_cal_zeroshot.parquet")
    test = pd.read_parquet(out / "predictions_test_zeroshot.parquet")
    model_cols = [c for c in cal.columns if c.startswith("p_")]

    coef_rows = []
    test_recal = test.copy()
    for mc in model_cols:
        name = mc[2:]
        test_recal[f"{mc}_Z"] = test[mc]
        for mode in ("R1", "R2"):
            params = fit_recalibration(cal["y"].to_numpy(), cal[mc].to_numpy(), mode=mode)
            test_recal[f"{mc}_{mode}"] = apply_recalibration(test[mc].to_numpy(), params)
            st = params["status"]
            coef_rows.append({"model": name, "strategy": mode, "a": params["a"], "b": params["b"],
                              "n_cal": st["n_cal"], "n_pos_cal": st["n_pos"],
                              "converged": st["converged"], "degenerate": st["degenerate"],
                              "note": st["note"]})
    test_recal.to_parquet(out / "predictions_test_recal.parquet", index=False)   # PRIVATE
    pd.DataFrame(coef_rows).to_csv(out / "calibration_coefficients.csv", index=False)
    print(pd.DataFrame(coef_rows).to_string())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 04_fit_recalibration.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
