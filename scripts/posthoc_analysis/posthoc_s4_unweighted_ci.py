# -*- coding: utf-8 -*-
"""Post-hoc 2026-11-16 patient-clustered CIs for unweighted high-capacity
VitalDB internal Z predictions.

NOT a historical 2026-10-15 L4 or 2026-10-21 v11 output.
No retraining. Frozen unweighted bundles only. Existing VitalDB minutes +
frozen split are used to rebuild TEST windows under the original primary
TaskSpec (strict, H=5).

If unweighted_Z point estimates do not match outputs/ablation/internal_ablation.csv
within the stated tolerance, the script writes a mismatch report and does
not emit manuscript-ready CIs.

Outputs stay under the 20261116 results_posthoc directory. Per-window
predictions are written only to that server directory (not for packaging
or off-machine transfer).

--- EDITOR COPY: path-redacted 2026-11-23 ---
The historical absolute host prefix and the historical Anaconda environment
shebang have been replaced with #!python3 and environment-variable-based
path resolution.
Scientific logic is unchanged from the recovered historical script.
Original (unredacted) is retained only in work/notes/author_internal_unredacted/.
Original SHA256: 11dcac77fc55e05f791a8906561fd2fcb80b29894d4d1e9ca6066cdd88e49b56
Recovered from: BJAN-D-26-01127_editorial_response_20261116/notes/ (three
  byte-identical copies existed on the host server).
This is the actual 2026-11-16 execution script, not a new analysis.
"""
import json, os, sys, traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
# Paths are resolved from environment variables.
# Set BJAN_ISO_20261116 to the 16 November editorial-response isolate root.
# Set BJAN_1015_V1 to the 1015_v1 analysis directory (contains data/, src/, etc.).
# Set BJAN_POSTHOC_OUT to the desired output directory (default: ISO/results_posthoc_20261116).
# These paths point to governed data environments and are not included in this package.
ISO = Path(os.environ.get(
    "BJAN_ISO_20261116",
    "path/to/BJAN_EDITORIAL_RESPONSE_20261116_ISOL",  # redacted host path
))
BASE = Path(os.environ.get(
    "BJAN_1015_V1",
    "path/to/1015_V1_ANALYSIS_DIR",  # redacted host path
))
OUT = Path(os.environ.get("BJAN_POSTHOC_OUT", str(ISO / "results_posthoc_20261116")))
OUT.mkdir(parents=True, exist_ok=True)
LOGDIR = ISO / "logs"
LOGDIR.mkdir(parents=True, exist_ok=True)

SRC = BASE / "src"
sys.path.insert(0, str(SRC))
from common.events import TaskSpec
from common.windows import build_dataset
from common import predictors as P
from common import metrics as M
from common.bootstrap import make_patient_resamples

SEED = 42
N_BOOT = 2000
# v11 printed 4-decimal points; require close absolute agreement before CIs
TOL = {"auroc": 5e-4, "ap": 5e-4, "brier": 5e-5}


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S %z")
    line = f"{ts} {msg}"
    print(line, flush=True)


def load_minutes_with_split():
    minutes = pd.read_parquet(BASE / "data" / "vitaldb_minutes_1015v1.parquet")
    split = pd.read_csv(BASE / "data" / "vitaldb_split_1015v1.csv", dtype={"case_id": str})
    minutes["case_id"] = minutes["case_id"].astype(str)
    smap = dict(zip(split.case_id, split.split))
    minutes["split"] = minutes["case_id"].map(smap)
    return minutes


def bootstrap_discrim(y, p, resamples, alpha=0.05):
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
    au, apv, br = [], [], []
    n_fail = 0
    for idx in resamples:
        yb = y[idx]
        pb = p[idx]
        s = yb.sum()
        if s == 0 or s == len(yb):
            n_fail += 1
            continue
        try:
            au.append(roc_auc_score(yb, pb))
            apv.append(average_precision_score(yb, pb))
            br.append(brier_score_loss(yb, pb))
        except Exception:
            n_fail += 1

    def q(v):
        return (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))) if v else (float("nan"), float("nan"))

    return {"auroc": q(au), "ap": q(apv), "brier": q(br), "n_fail": n_fail, "n_ok": len(au)}


def main():
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S %z")
    log(f"START posthoc S4 unweighted CI  started={started}")
    proto = yaml.safe_load((BASE / "config" / "protocol.yaml").read_text())
    n_boot = int(proto["bootstrap"]["n_boot"])
    seed = int(proto["bootstrap"]["seed"])
    assert n_boot == N_BOOT and seed == SEED
    spec = TaskSpec(horizon=int(proto["task"]["horizon"]))

    minutes = load_minutes_with_split()
    test_min = minutes[minutes.split == "test"]
    log(f"test minutes rows={len(test_min)} cases={test_min.case_id.nunique()}")
    dste = build_dataset(test_min, spec, allow_ffill=False)
    y = np.asarray(dste["y"])
    pids = np.asarray(dste["patient_group_id"])
    log(f"test windows n={len(y)} n_pos={int(y.sum())} n_patients={pd.Series(pids).nunique()}")

    ABL = BASE / "models_ablation"
    variants = {
        "xgboost": ("xgboost_unweighted", ABL / "xgboost_unweighted"),
        "sequence": ("sequence_unweighted", ABL / "sequence_unweighted"),
    }
    hist = pd.read_csv(BASE / "outputs" / "ablation" / "internal_ablation.csv")
    preds = {}
    point_rows = []
    mismatches = []
    for name, (bundle_name, bundle_dir) in variants.items():
        log(f"predict {name} from {bundle_dir}")
        b = P.load_bundle(ABL, bundle_name)
        p = np.asarray(P.predict(ABL, bundle_name, b, dste), dtype=float)
        preds[name] = p
        base = M.discrimination(y, p)
        br = M.brier(y, p)
        row = {
            "model": name,
            "weighting": "unweighted_Z",
            "n": int(base["n"]),
            "n_pos": int(base["n_pos"]),
            "auroc": float(base["auroc"]),
            "ap": float(base["ap"]),
            "brier": float(br),
        }
        href = hist[(hist.variant == name) & (hist.weighting == "unweighted_Z")].iloc[0]
        for metric in ("auroc", "ap", "brier"):
            hval = float(href[metric])
            diff = abs(row[metric] - hval)
            row[f"hist_{metric}"] = hval
            row[f"absdiff_{metric}"] = diff
            if diff > TOL[metric]:
                mismatches.append({"model": name, "metric": metric, "new": row[metric], "hist": hval, "diff": diff, "tol": TOL[metric]})
        point_rows.append(row)
        log(f"  {name} auroc={row['auroc']:.6f} ap={row['ap']:.6f} brier={row['brier']:.6f}")

    point_df = pd.DataFrame(point_rows)
    point_path = OUT / "s4_unweighted_Z_point_compare_20261116.csv"
    point_df.to_csv(point_path, index=False)

    meta = {
        "created": started,
        "timezone": "Asia/Shanghai",
        "label": "POSTHOC_2026-11-16_NOT_HISTORICAL",
        "n_boot": n_boot,
        "seed": seed,
        "cluster": "patient_group_id",
        "definition": "L4_internal_eval.bootstrap_discrim + protocol.yaml bootstrap",
        "models": "frozen models_ablation unweighted bundles; no retraining",
        "windows": "rebuilt from vitaldb_minutes_1015v1 + vitaldb_split_1015v1, test, TaskSpec H=5, strict (allow_ffill=False)",
        "point_source_for_match": str(BASE / "outputs/ablation/internal_ablation.csv"),
        "mismatches": mismatches,
        "tol": TOL,
        "n_windows": int(len(y)),
        "n_pos": int(y.sum()),
        "n_patients": int(pd.Series(pids).nunique()),
    }
    if mismatches:
        (OUT / "s4_unweighted_CI_BLOCKED_point_mismatch_20261116.json").write_text(json.dumps(meta, indent=2))
        log("BLOCKED: point estimates do not match historical unweighted_Z within tolerance; CIs not emitted as manuscript-ready")
        print("POSTHOC_S4_STATUS=BLOCKED_MISMATCH")
        return 2

    log(f"point estimates matched; starting n_boot={n_boot} patient-clustered bootstrap")
    resamples = make_patient_resamples(pids, n_boot=n_boot, seed=seed)
    rows = []
    for name, p in preds.items():
        ci = bootstrap_discrim(y, p, resamples)
        rec = point_df[point_df.model == name].iloc[0].to_dict()
        rec.update({
            "auroc_lo": ci["auroc"][0],
            "auroc_hi": ci["auroc"][1],
            "ap_lo": ci["ap"][0],
            "ap_hi": ci["ap"][1],
            "brier_lo": ci["brier"][0],
            "brier_hi": ci["brier"][1],
            "boot_fail": ci["n_fail"],
            "boot_ok": ci["n_ok"],
            "created": "2026-11-16_posthoc",
            "note": "Post-hoc 2026-11-16; not a historical L4/v11 output.",
        })
        rows.append(rec)
        log(f"  CI {name} AUROC=({ci['auroc'][0]:.6f},{ci['auroc'][1]:.6f}) AP=({ci['ap'][0]:.6f},{ci['ap'][1]:.6f}) Brier=({ci['brier'][0]:.6f},{ci['brier'][1]:.6f})")

    ci_path = OUT / "s4_unweighted_Z_CI_posthoc_20261116.csv"
    pd.DataFrame(rows).to_csv(ci_path, index=False)
    meta["status"] = "OK"
    meta["ci_path"] = str(ci_path)
    (OUT / "s4_unweighted_Z_CI_posthoc_20261116_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"WROTE {ci_path}")
    print("POSTHOC_S4_STATUS=OK")
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:
        traceback.print_exc()
        print("POSTHOC_S4_STATUS=FAILED")
        rc = 1
    sys.exit(rc)
