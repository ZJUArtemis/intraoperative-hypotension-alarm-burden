# -*- coding: utf-8 -*-
"""
L3_train.py | Topic 1 (1015_v1) | Train the four frozen models on VitalDB.

All models share the 20-min MAP+HR window + unified risk set/labels. Deep model
structure/hyperparams chosen on VitalDB VAL only. Scalers + prob maps FROZEN here
and exported as portable bundles (so MOVER inference is identical).

Outputs per model under models/<name>/: bundle files + model_manifest entries.
"""
import os, sys, json, hashlib, logging, pickle
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"; DATA = HERE.parent / "data"
MODELS = HERE.parent / "models"; LOGDIR = HERE.parent / "outputs" / "logs"
for d in (MODELS, LOGDIR): d.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SRC))
from common.events import TaskSpec
from common.windows import build_dataset
from common.models import trend_features, xgb_features, build_sequence_model
from common import metrics as M

SEED = 42


def seed_all():
    import random, torch
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)


def load_splits(spec, allow_ffill=False):
    minutes = pd.read_parquet(DATA / "vitaldb_minutes_1015v1.parquet")
    split = pd.read_csv(DATA / "vitaldb_split_1015v1.csv", dtype={"case_id": str})
    smap = dict(zip(split.case_id, split.split))
    minutes["split"] = minutes["case_id"].map(smap)
    out = {}
    for name in ("train", "val", "test"):
        sub = minutes[minutes.split == name]
        ds = build_dataset(sub, spec, allow_ffill=allow_ffill)
        out[name] = ds
        logging.info(f"{name}: windows={0 if ds is None else len(ds['y'])} "
                     f"pos_rate={0 if ds is None else ds['y'].mean():.4f}")
    return out


def _feat_matrix(ds, fn):
    return np.stack([fn(xm, xh) for xm, xh in zip(ds["X_map"], ds["X_hr"])])


def fit_map_only(dstr, dsva):
    """risk = -current MAP; map to probability by train-set logistic on current MAP."""
    from sklearn.linear_model import LogisticRegression
    Xtr = dstr["X_map"][:, -1].reshape(-1, 1); ytr = dstr["y"]
    lr = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
    return {"kind": "map_only", "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist()}


def predict_map_only(bundle, ds):
    from scipy.special import expit
    x = ds["X_map"][:, -1]
    return expit(bundle["coef"][0][0] * x + bundle["intercept"][0])


def fit_trend_lr(dstr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xtr = _feat_matrix(dstr, trend_features); ytr = dstr["y"]
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=2000, class_weight=None).fit(sc.transform(Xtr), ytr)
    return {"kind": "trend_lr", "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
            "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist()}


def predict_trend_lr(bundle, ds):
    from scipy.special import expit
    X = _feat_matrix(ds, trend_features)
    Xs = (X - np.array(bundle["scaler_mean"])) / np.array(bundle["scaler_scale"])
    z = Xs @ np.array(bundle["coef"][0]) + bundle["intercept"][0]
    return expit(z)


def fit_xgboost(dstr, dsva):
    import xgboost as xgb
    Xtr = _feat_matrix(dstr, xgb_features); ytr = dstr["y"]
    Xva = _feat_matrix(dsva, xgb_features); yva = dsva["y"]
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                            eval_metric="aucpr", early_stopping_rounds=30, random_state=SEED)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    path = MODELS / "xgboost" / "model.json"; path.parent.mkdir(parents=True, exist_ok=True)
    clf.save_model(str(path))
    return {"kind": "xgboost", "model_file": "xgboost/model.json", "scale_pos_weight": spw}


def predict_xgboost(bundle, ds):
    import xgboost as xgb
    clf = xgb.XGBClassifier(); clf.load_model(str(MODELS / bundle["model_file"]))
    X = _feat_matrix(ds, xgb_features)
    return clf.predict_proba(X)[:, 1]


def _standardize_seq(ds, mean, std):
    X = np.stack([ds["X_map"], ds["X_hr"]], axis=-1).astype(np.float32)  # (N,T,2)
    return (X - mean) / std


def fit_sequence(dstr, dsva, epochs=40, bs=256, lr=1e-3):
    import torch, torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr_raw = np.stack([dstr["X_map"], dstr["X_hr"]], -1).astype(np.float32)
    mean = Xtr_raw.reshape(-1, 2).mean(0); std = Xtr_raw.reshape(-1, 2).std(0) + 1e-6
    Xtr = (Xtr_raw - mean) / std; ytr = dstr["y"].astype(np.float32)
    Xva = _standardize_seq(dsva, mean, std); yva = dsva["y"].astype(np.float32)

    model = build_sequence_model(input_dim=2).to(dev)
    pos = ytr.sum(); neg = len(ytr) - pos
    pw = torch.tensor([neg / max(pos, 1)], device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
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
        logging.info(f"[seq] epoch {ep} val_AP={ap:.4f}")
        if ap > best_ap:
            best_ap = ap; best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(best_state)
    path = MODELS / "sequence" / "state_dict.pth"; path.parent.mkdir(parents=True, exist_ok=True)
    import torch as T; T.save(best_state, str(path))
    return {"kind": "sequence", "state_file": "sequence/state_dict.pth",
            "seq_mean": mean.tolist(), "seq_std": std.tolist(),
            "arch": {"input_dim": 2, "d_model": 64, "nhead": 4, "nlayers": 2, "dropout": 0.2},
            "val_ap": float(best_ap)}


def predict_sequence(bundle, ds):
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sequence_model(**bundle["arch"]).to(dev)
    model.load_state_dict(torch.load(str(MODELS / bundle["state_file"]), map_location=dev))
    model.eval()
    X = _standardize_seq(ds, np.array(bundle["seq_mean"]), np.array(bundle["seq_std"]))
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(X).to(dev))).cpu().numpy()
    return p


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(LOGDIR / f"{ts}_L3_train.log"), logging.StreamHandler()])
    seed_all()
    spec = TaskSpec()
    data = load_splits(spec)
    dstr, dsva = data["train"], data["val"]

    manifest = {"created": ts, "task": spec.__dict__, "models": {}}
    bundles = {}
    bundles["map_only"] = fit_map_only(dstr, dsva); logging.info("fit map_only")
    bundles["trend_lr"] = fit_trend_lr(dstr); logging.info("fit trend_lr")
    bundles["xgboost"] = fit_xgboost(dstr, dsva); logging.info("fit xgboost")
    bundles["sequence"] = fit_sequence(dstr, dsva); logging.info("fit sequence")

    for name, b in bundles.items():
        p = MODELS / name; p.mkdir(parents=True, exist_ok=True)
        with open(p / "bundle.json", "w") as f:
            json.dump(b, f, indent=2)
        manifest["models"][name] = b.get("kind", name)
    with open(MODELS / "model_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    logging.info("saved all bundles + manifest")


if __name__ == "__main__":
    main()
