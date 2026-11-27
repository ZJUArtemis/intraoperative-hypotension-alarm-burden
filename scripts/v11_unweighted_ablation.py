# -*- coding: utf-8 -*-
"""
v11_unweighted_ablation.py | Topic 1 (1015_v1) | P0 Task 1 (internal half).

Retrains UNWEIGHTED XGBoost (scale_pos_weight=1) and UNWEIGHTED Transformer
(pos_weight=1) on the FROZEN VitalDB 1015_v1 split, with every other choice
(features, architecture, optimiser, seed, eligibility/label spec, eval pipeline)
held identical to the weighted originals in L3_train.py / L4_internal_eval.py.

Goal: separate a class-weighting CALIBRATION ARTEFACT from a genuine cross-cohort
performance change. We therefore report, on the internal held-out TEST split, for
both the weighted (existing bundles) and newly retrained unweighted variants:
  AUROC, AUPRC, Brier, CITL, calibration slope/intercept, and Brier skill score
  vs a constant-prevalence reference, BEFORE and AFTER intercept-only recalibration.

Recalibration here is INTERNAL-only (intercept fit on the VitalDB VALIDATION split,
applied to the VitalDB TEST split) so there is NO test-set leakage and NO MOVER data
involved. The external (MOVER) half of this ablation runs on the UCI host via
v11_host_mover_analyses.py using the exported unweighted bundles.

Writes:
  models_ablation/<variant>/...            retrained unweighted bundles (separate dir)
  outputs/ablation/internal_ablation.csv   the full comparison table
  outputs/ablation/recal_coeffs_internal.csv
Read-only w.r.t. the frozen models/ and data/. Never touches RAW_DATA.
"""
import os, sys, json, logging
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "src"; DATA = ROOT / "data"
MODELS = ROOT / "models"                      # frozen WEIGHTED bundles (read-only)
ABL = ROOT / "models_ablation"                # retrained UNWEIGHTED bundles
OUT = ROOT / "outputs" / "ablation"
LOGDIR = ROOT / "outputs" / "logs"
RAW_ROOTS = [Path("path/to/vitaldb_open_dataset"),
             Path("path/to/other_physionet_mirror"),
             Path("path/to/other_physionet_mirror")]
for d in (ABL, OUT, LOGDIR): d.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))
from common.events import TaskSpec
from common.windows import build_dataset
from common.models import (trend_features, xgb_features, build_sequence_model,
                           xgb_features_batch)
from common import metrics as M
from common import predictors as P

SEED = 42


def safe_path(p):
    r = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not r.startswith(str(root.resolve())), f"FATAL: write to raw path {root}"
    return Path(p)


def seed_all():
    import random, torch
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)


def load_splits(spec):
    minutes = pd.read_parquet(DATA / "vitaldb_minutes_1015v1.parquet")
    split = pd.read_csv(DATA / "vitaldb_split_1015v1.csv", dtype={"case_id": str})
    minutes["case_id"] = minutes["case_id"].astype(str)
    smap = dict(zip(split.case_id, split.split))
    minutes["split"] = minutes["case_id"].map(smap)
    out = {}
    for name in ("train", "val", "test"):
        out[name] = build_dataset(minutes[minutes.split == name], spec, allow_ffill=False)
    return out


# ---- retrain the two high-capacity models WITHOUT class weighting --------------
def fit_xgb_unweighted(dstr, dsva):
    import xgboost as xgb
    Xtr = xgb_features_batch(dstr["X_map"], dstr["X_hr"]); ytr = dstr["y"]
    Xva = xgb_features_batch(dsva["X_map"], dsva["X_hr"]); yva = dsva["y"]
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=1.0,
                            eval_metric="aucpr", early_stopping_rounds=30, random_state=SEED)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    d = safe_path(ABL / "xgboost_unweighted"); d.mkdir(parents=True, exist_ok=True)
    clf.save_model(str(d / "model.json"))
    bundle = {"kind": "xgboost", "model_file": "xgboost_unweighted/model.json",
              "scale_pos_weight": 1.0}
    json.dump(bundle, open(d / "bundle.json", "w"), indent=2)
    return bundle


def fit_seq_unweighted(dstr, dsva, epochs=40, bs=256, lr=1e-3):
    import torch, torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr_raw = np.stack([dstr["X_map"], dstr["X_hr"]], -1).astype(np.float32)
    mean = Xtr_raw.reshape(-1, 2).mean(0); std = Xtr_raw.reshape(-1, 2).std(0) + 1e-6
    Xtr = (Xtr_raw - mean) / std; ytr = dstr["y"].astype(np.float32)
    Xva_raw = np.stack([dsva["X_map"], dsva["X_hr"]], -1).astype(np.float32)
    Xva = (Xva_raw - mean) / std; yva = dsva["y"].astype(np.float32)

    model = build_sequence_model(input_dim=2).to(dev)
    crit = nn.BCEWithLogitsLoss()  # pos_weight = 1 (unweighted)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=bs, shuffle=True)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))
    best_ap, best_state, patience, bad = -1, None, 8, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in tl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(dev == "cuda")):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(torch.tensor(Xva).to(dev))).cpu().numpy()
        ap = M.average_precision_from(yva, pv)
        logging.info(f"[seq_unweighted] epoch {ep} val_AP={ap:.4f}")
        if ap > best_ap:
            best_ap = ap; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    d = safe_path(ABL / "sequence_unweighted"); d.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, str(d / "state_dict.pth"))
    bundle = {"kind": "sequence", "state_file": "sequence_unweighted/state_dict.pth",
              "seq_mean": mean.tolist(), "seq_std": std.tolist(),
              "arch": {"input_dim": 2, "d_model": 64, "nhead": 4, "nlayers": 2, "dropout": 0.2},
              "val_ap": float(best_ap)}
    json.dump(bundle, open(d / "bundle.json", "w"), indent=2)
    return bundle


# ---- intercept-only recalibration fit on VAL, applied to TEST (no leakage) ------
def fit_intercept(y, p, eps=1e-6):
    import statsmodels.api as sm
    off = M._logit(p, eps)
    res = sm.GLM(np.asarray(y, float), np.ones((len(y), 1)),
                 family=sm.families.Binomial(), offset=off).fit()
    return float(res.params[0])


def apply_intercept(p, a, eps=1e-6):
    from scipy.special import expit
    return expit(a + M._logit(p, eps))


def metrics_row(variant, weighting, y, p):
    base = M.discrimination(y, p)
    prev = float(np.mean(y)); ref = prev * (1 - prev)
    br = M.brier(y, p)
    ci = M.calibration_slope_intercept(y, p)
    return {"variant": variant, "weighting": weighting,
            "n": base["n"], "n_pos": base["n_pos"], "pos_rate": round(prev, 4),
            "auroc": round(base["auroc"], 4), "ap": round(base["ap"], 4),
            "brier": round(br, 4), "citl": round(M.calibration_in_the_large(y, p), 4),
            "cal_slope": round(ci["slope"], 4), "cal_intercept": round(ci["intercept"], 4),
            "brier_skill_vs_prev": round(1 - br / ref, 4), "ref_brier": round(ref, 4)}


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(LOGDIR / f"{ts}_v11_ablation.log"),
                                  logging.StreamHandler()])
    seed_all()
    spec = TaskSpec()
    data = load_splits(spec)
    dstr, dsva, dste = data["train"], data["val"], data["test"]
    logging.info(f"windows train={len(dstr['y'])} val={len(dsva['y'])} test={len(dste['y'])} "
                 f"test_pos_rate={dste['y'].mean():.4f}")

    # retrain unweighted
    logging.info("retraining unweighted XGBoost ...")
    xgb_u = fit_xgb_unweighted(dstr, dsva)
    logging.info("retraining unweighted Transformer ...")
    seq_u = fit_seq_unweighted(dstr, dsva)

    rows, coeffs = [], []
    y_te = dste["y"]; y_va = dsva["y"]
    # weighted originals (frozen bundles) + unweighted retrains
    variants = [
        ("xgboost", "weighted",   lambda ds: P.predict(MODELS, "xgboost", P.load_bundle(MODELS, "xgboost"), ds)),
        ("xgboost", "unweighted", lambda ds: P.predict(ABL, "xgboost_unweighted", xgb_u, ds)),
        ("sequence", "weighted",   lambda ds: P.predict(MODELS, "sequence", P.load_bundle(MODELS, "sequence"), ds)),
        ("sequence", "unweighted", lambda ds: P.predict(ABL, "sequence_unweighted", seq_u, ds)),
    ]
    for name, wtg, predfn in variants:
        p_te = predfn(dste); p_va = predfn(dsva)
        rows.append(metrics_row(name, f"{wtg}_Z", y_te, p_te))
        a = fit_intercept(y_va, p_va)                 # fit on VAL only
        coeffs.append({"variant": name, "weighting": wtg, "recal_intercept_val": round(a, 4)})
        rows.append(metrics_row(name, f"{wtg}_R1", y_te, apply_intercept(p_te, a)))
        logging.info(f"{name} {wtg}: Z/R1 done (val intercept a={a:.4f})")

    df = pd.DataFrame(rows)
    df.to_csv(safe_path(OUT / "internal_ablation.csv"), index=False)
    pd.DataFrame(coeffs).to_csv(safe_path(OUT / "recal_coeffs_internal.csv"), index=False)
    print(df.to_string(index=False))
    print("\nWROTE", OUT / "internal_ablation.csv", "and recal_coeffs_internal.csv")
    print("WROTE unweighted bundles under", ABL)


if __name__ == "__main__":
    main()
