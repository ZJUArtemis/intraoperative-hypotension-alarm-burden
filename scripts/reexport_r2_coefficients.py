# -*- coding: utf-8 -*-
"""Re-export R1/R2 coefficients from existing cal/test prediction arrays.

2026-11-16 (Asia/Shanghai). Does not retrain. Does not invent historical a2.
Requires a predictions file with columns at least:
  split (cal/test or val/test), y, and one probability column per model.

This script is intended for a later local Air run if host-run prediction
arrays exist there. It must not be used to copy MOVER individual-level data
off the Air machine.

Example:
  python scripts/reexport_r2_coefficients.py --pred path/to/predictions.parquet \\
      --out path/to/recal_coeffs_posthoc_20261116.csv
"""
import argparse, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bspc" / "04_host_package"))

from common.recal_export import recal_export_fields, historical_export_fields


def _load_evallib():
    import bspc_evallib as EV
    return EV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="CSV or parquet with split,y,<model cols>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="xgboost,sequence")
    ap.add_argument("--cal-name", default="cal", help="split value for the adaptation set")
    args = ap.parse_args()

    pred_path = Path(args.pred)
    if pred_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(pred_path)
    else:
        df = pd.read_csv(pred_path)
    if "split" not in df.columns or "y" not in df.columns:
        raise SystemExit("predictions must contain columns: split, y, and model probability columns")

    EV = _load_evallib()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    cal = df[df["split"] == args.cal_name]
    if cal.empty:
        # common alias
        cal = df[df["split"].isin(["cal", "val", "adapt"])]
        if cal.empty:
            raise SystemExit(f"no rows for adaptation split={args.cal_name!r}")
    rows = []
    for nm in models:
        if nm not in df.columns:
            raise SystemExit(f"missing probability column {nm}")
        a = EV.fit_intercept(cal["y"].to_numpy(), cal[nm].to_numpy())
        a2, b2 = EV.fit_intercept_slope(cal["y"].to_numpy(), cal[nm].to_numpy())
        for strat in ("Z", "R1", "R2"):
            exp = recal_export_fields(strat, a, a2, b2)
            hist = historical_export_fields(strat, a, a2, b2)
            rows.append({
                "model": nm,
                "strategy": strat,
                "recal_fit_set": "cal_or_adaptation",
                "recal_a": exp["recal_a"],
                "recal_b": exp["recal_b"],
                "historical_export_recal_a": hist["recal_a"],
                "historical_export_recal_b": hist["recal_b"],
                "a_r1": a,
                "a2": a2,
                "b2": b2,
                "script_version_date": "2026-11-16",
                "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S %z"),
                "note": "Newly fitted/re-exported coefficients, not recovered historical 2026-10-27 a2. R2 uses joint (a2,b2).",
            })
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, "n_rows", len(rows))


if __name__ == "__main__":
    main()
