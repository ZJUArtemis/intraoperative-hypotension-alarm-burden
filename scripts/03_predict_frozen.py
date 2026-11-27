# -*- coding: utf-8 -*-
"""
03_predict_frozen.py | Topic 1 (1015_v1) | MOVER Stage M2: fully frozen inference.

Loads VitalDB model bundles + frozen scalers and predicts on cal + test datasets.
NO re-standardization on MOVER. Writes PRIVATE per-window predictions (stay on
server). Zero-shot = model "Z".

Usage: python scripts/03_predict_frozen.py config/paths.yaml
"""
import sys, pickle, json
from pathlib import Path
import numpy as np, pandas as pd, yaml

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from common import predictors as P


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg.get("output_dir", "outputs"))
    models_dir = HERE.parent / cfg.get("models_dir", "models")
    with open(out / "mover_datasets.pkl", "rb") as f:
        data = pickle.load(f)
    manifest = json.load(open(models_dir / "model_manifest.json"))
    names = list(manifest["models"].keys())

    preds = {}
    for subset in ("cal", "test"):
        ds = data[subset]
        if ds is None:
            continue
        rows = {"case_id": ds["case_id"], "patient_group_id": ds["patient_group_id"],
                "t": ds["t"], "y": ds["y"]}
        for nm in names:
            b = P.load_bundle(models_dir, nm)
            rows[f"p_{nm}"] = P.predict(models_dir, nm, b, ds)
        preds[subset] = pd.DataFrame(rows)
        preds[subset].to_parquet(out / f"predictions_{subset}_zeroshot.parquet", index=False)
        print(f"[{subset}] wrote predictions: {len(preds[subset])} windows, models={names}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 03_predict_frozen.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
