# -*- coding: utf-8 -*-
"""Build a tiny SYNTHETIC frozen-inference fixture (no patient data).

Writes:
  fixtures/synthetic_test_ds.pkl
  fixtures/expected_predictions.csv
  fixtures/GOLDEN_FIXTURE_README.md

Dated 2026-11-16 (Asia/Shanghai). This is a new consistency fixture for unit
tests, not a recovered historical L5 dry-run golden file.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

from common.events import TaskSpec
from common.windows import build_dataset
from common import predictors as P


def _synthetic_minutes(n_cases=8, duration=80, seed=20261116):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(1, n_cases + 1):
        pid = f"SYNTH_P{1 + (c - 1) // 2}"
        cid = f"SYNTH_C{c}"
        base = 78 + float(rng.normal(0, 4))
        maps = base + np.cumsum(rng.normal(0, 1.2, duration))
        hrs = rng.normal(72, 6, duration)
        # a few short hypotensive dips so some positive labels exist
        for _ in range(int(rng.integers(1, 3))):
            s = int(rng.integers(25, duration - 8))
            L = int(rng.integers(2, 5))
            maps[s:s + L] -= float(rng.uniform(18, 28))
        for t in range(duration):
            rows.append({
                "case_id": cid,
                "patient_group_id": pid,
                "minute_idx": t,
                "map": float(maps[t]),
                "hr": float(hrs[t]),
                "map_observed": 1,
                "hr_observed": 1,
            })
    return pd.DataFrame(rows)


def main():
    models_dir = ROOT / "models"
    manifest = json.load(open(models_dir / "model_manifest.json"))
    names = list(manifest["models"].keys()) if isinstance(manifest.get("models"), dict) else list(manifest["models"])
    minutes = _synthetic_minutes()
    ds = build_dataset(minutes, TaskSpec(horizon=5), allow_ffill=False)
    if len(ds["y"]) < 10:
        raise SystemExit(f"synthetic dataset too small: n={len(ds['y'])}")
    # cap size for a light fixture
    n = min(len(ds["y"]), 128)
    ds_small = {k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in ds.items() if k != "event_starts"}
    # keep event_starts only if present; not required for predict
    if "event_starts" in ds:
        ds_small["event_starts"] = {}

    cols = {"y": ds_small["y"]}
    for name in names:
        b = P.load_bundle(models_dir, name)
        p = P.predict(models_dir, name, b, ds_small)
        cols[f"p_{name}"] = p
    golden = pd.DataFrame(cols)
    ds_path = HERE / "synthetic_test_ds.pkl"
    gp = HERE / "expected_predictions.csv"
    with ds_path.open("wb") as f:
        pickle.dump(ds_small, f)
    golden.to_csv(gp, index=False)
    (HERE / "GOLDEN_FIXTURE_README.md").write_text(
        "# Synthetic golden inference fixture\n\n"
        "Created 2026-11-16 (Asia/Shanghai) by make_golden_inference_fixture.py.\n"
        "Synthetic windows only; no VitalDB or MOVER patient records.\n"
        "Not a historical L5 dry-run golden file.\n"
        f"n_windows={len(golden)} models={names}\n"
    )
    print(f"wrote {ds_path} and {gp} n={len(golden)} models={names}")


if __name__ == "__main__":
    main()
