# -*- coding: utf-8 -*-
"""Frozen inference reproducibility: same bundle + same windows -> same probs,
and predictions match the stored golden fixture.

The optional fixture under fixtures/ is a 2026-11-16 synthetic consistency
check (see fixtures/make_golden_inference_fixture.py). It is not a historical
L5 dry-run golden file and does not use patient data.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def test_golden_predictions_match():
    gp = ROOT / "fixtures" / "expected_predictions.csv"
    ds_path = ROOT / "fixtures" / "synthetic_test_ds.pkl"
    if not gp.exists() or not ds_path.exists():
        pytest.skip(
            "No synthetic golden fixture yet (run fixtures/make_golden_inference_fixture.py). "
            "This skip is not a pass of historical L5 dry-run predictions."
        )
    import pickle
    from common import predictors as P
    ds = pickle.load(open(ds_path, "rb"))
    models_dir = ROOT / "models"
    manifest = json.load(open(models_dir / "model_manifest.json"))
    golden = pd.read_csv(gp)
    names = list(manifest["models"].keys()) if isinstance(manifest.get("models"), dict) else list(manifest["models"])
    for name in names:
        b = P.load_bundle(models_dir, name)
        p = P.predict(models_dir, name, b, ds)
        exp = golden[f"p_{name}"].to_numpy()
        assert np.allclose(p, exp, atol=1e-5), f"{name} predictions drifted from golden"
    print("golden predictions match for all models")


if __name__ == "__main__":
    import traceback
    try:
        test_golden_predictions_match()
        print("PASS test_golden_predictions_match")
    except pytest.skip.Exception as e:
        print(f"SKIP test_golden_predictions_match: {e}")
    except Exception:
        print("FAIL test_golden_predictions_match"); traceback.print_exc(); sys.exit(1)
