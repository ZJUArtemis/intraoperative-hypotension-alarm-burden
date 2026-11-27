# -*- coding: utf-8 -*-
"""
train_horizon_models.py | Topic 1 (1015_v1) | BSPC Stage 2-3 model training.

Trains the UNWEIGHTED model family (BSPC primary) independently for each prediction
horizon H in {5, 10, 15} on the FROZEN VitalDB patient-level split, with every other
choice identical to the frozen 1015_v1 protocol (20-min MAP+HR input, same event
definition, same scalers fitted on train only, hyperparameters chosen on VAL).

    map_only   logistic on current MAP            (no class weighting by construction)
    trend_lr   logistic on 7 hand features        (class_weight=None)
    xgboost    XGBoost on 31 features             (scale_pos_weight=1)
    sequence   Transformer d_model=64             (BCEWithLogitsLoss, pos_weight=1)

Weighted (class-weighted) variants are NOT retrained here: for H=5 the frozen
weighted bundles already exist under models/ and are used only as the mechanism
ablation (BSPC §4). For H=10/15 the ablation is reported as not run (stated).

Outputs: external_validation/models_by_horizon/H{h}/{map_only,trend_lr,xgboost,sequence}/ + bundle.json,
         external_validation/models_by_horizon/manifest_H{h}.json, plus val-frozen thresholds under
         external_validation/models_by_horizon/thresholds_H{h}.json (target window sensitivity 0.80, VAL only).

Usage: python external_validation/train_horizon_models.py [--horizons 5 10 15]
"""
import sys, json, argparse, logging
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

RAW_ROOTS = [Path("path/to/vitaldb_open_dataset"),
             Path("path/to/other_physionet_mirror"),
             Path("path/to/other_physionet_mirror")]
DATA = REPO / "data"
OUTMODELS = HERE / "models_by_horizon"
LOGDIR = REPO / "outputs" / "internal_validation" / "logs"
SEED = 42
TARGET_SENS = 0.80


def safe_path(p):
    rp = str(Path(p).resolve())
    for root in RAW_ROOTS:
        assert not rp.startswith(str(root.resolve())), f"FATAL raw path: {root}"
    return Path(p)


def seed_all():
    import random, torch
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True


def load_splits(spec):
    from common.windows import build_dataset
    minutes = pd.read_parquet(DATA / "vitaldb_minutes_1015v1.parquet")
    split = pd.read_csv(DATA / "vitaldb_split_1015v1.csv", dtype={"case_id": str})
    minutes["case_id"] = minutes["case_id"].astype(str)
    minutes["split"] = minutes["case_id"].map(dict(zip(split.case_id, split.split)))
    out = {}
    for name in ("train", "val", "test"):
        ds = build_dataset(minutes[minutes.split == name], spec)
        out[name] = ds
        logging.info(f"  {name}: windows={len(ds['y']):,} pos={int(ds['y'].sum()):,} "
                     f"rate={ds['y'].mean():.4f}")
    return out


# ---------------------------------------------------------------- fitters
def fit_map_only(dstr):
    from sklearn.linear_model import LogisticRegression
    X = dstr["X_map"][:, -1].reshape(-1, 1)
    lr = LogisticRegression(max_iter=1000, class_weight=None).fit(X, dstr["y"])
    return {"kind": "map_only", "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(),
            "class_weight": None}


def fit_trend_lr(dstr):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from common.models import trend_features_batch
    X = trend_features_batch(dstr["X_map"], dstr["X_hr"])
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(max_iter=2000, class_weight=None).fit(sc.transform(X), dstr["y"])
    return {"kind": "trend_lr", "scaler_mean": sc.mean_.tolist(),
            "scaler_scale": sc.scale_.tolist(), "coef": lr.coef_.tolist(),
            "intercept": lr.intercept_.tolist(), "class_weight": None}


def fit_xgboost(dstr, dsva, out_dir):
    import xgboost as xgb
    from common.models import xgb_features_batch
    Xtr = xgb_features_batch(dstr["X_map"], dstr["X_hr"]); ytr = dstr["y"]
    Xva = xgb_features_batch(dsva["X_map"], dsva["X_hr"]); yva = dsva["y"]
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=1.0,
                            eval_metric="aucpr", early_stopping_rounds=30,
                            random_state=SEED)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    path = out_dir / "xgboost" / "model.json"; path.parent.mkdir(parents=True, exist_ok=True)
    clf.save_model(str(path))
    return {"kind": "xgboost", "model_file": "xgboost/model.json", "scale_pos_weight": 1.0,
            "best_iteration": int(getattr(clf, "best_iteration", -1))}


def fit_sequence(dstr, dsva, out_dir, epochs=40, bs=256, lr=1e-3, patience=8):
    import torch, torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader
    from common.models import build_sequence_model
    from common.metrics import average_precision_from

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr_raw = np.stack([dstr["X_map"], dstr["X_hr"]], -1).astype(np.float32)
    mean = Xtr_raw.reshape(-1, 2).mean(0)
    std = Xtr_raw.reshape(-1, 2).std(0) + 1e-6
    Xtr = (Xtr_raw - mean) / std
    ytr = dstr["y"].astype(np.float32)
    Xva = ((np.stack([dsva["X_map"], dsva["X_hr"]], -1).astype(np.float32) - mean) / std)
    yva = dsva["y"]

    model = build_sequence_model(input_dim=2).to(dev)
    crit = nn.BCEWithLogitsLoss()          # pos_weight = 1 -> UNWEIGHTED (BSPC primary)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)),
                    batch_size=bs, shuffle=True)
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))

    best_ap, best_state, bad = -1.0, None, 0
    Xva_t = torch.tensor(Xva).to(dev)
    for ep in range(epochs):
        model.train()
        for xb, yb in tl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(dev == "cuda")):
                loss = crit(model(xb), yb)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(Xva_t)).cpu().numpy()
        ap = average_precision_from(yva, pv)
        logging.info(f"    [seq] epoch {ep + 1:02d} val_AP={ap:.4f}")
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                logging.info(f"    [seq] early stop at epoch {ep + 1}")
                break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    path = out_dir / "sequence" / "state_dict.pth"; path.parent.mkdir(parents=True, exist_ok=True)
    import torch as T; T.save(best_state, str(path))
    return {"kind": "sequence", "state_file": "sequence/state_dict.pth",
            "seq_mean": mean.tolist(), "seq_std": std.tolist(),
            "arch": {"input_dim": 2, "d_model": 64, "nhead": 4, "nlayers": 2, "dropout": 0.2},
            "val_ap": float(best_ap), "class_weight": None}


def freeze_thresholds(dsva, model_dir, names):
    from common import predictors as P
    from common.alarms import choose_threshold_for_sensitivity
    thr, detail = {}, {}
    for nm in names:
        b = P.load_bundle(model_dir, nm)
        p = P.predict(model_dir, nm, b, dsva)
        r = choose_threshold_for_sensitivity(dsva["y"], p, target_sens=TARGET_SENS)
        thr[nm] = r["threshold"]; detail[nm] = r
    return thr, detail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", nargs="+", type=int, default=[5, 10, 15])
    ap.add_argument("--models", nargs="+", default=["map_only", "trend_lr", "xgboost", "sequence"])
    args = ap.parse_args()

    safe_path(OUTMODELS); OUTMODELS.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(LOGDIR / f"{ts}_bspc_train.log"),
                                  logging.StreamHandler()])
    seed_all()
    from common.events import TaskSpec

    for H in args.horizons:
        spec = TaskSpec(horizon=H)
        logging.info(f"=== H={H} min ===")
        data = load_splits(spec)
        dstr, dsva = data["train"], data["val"]
        mdir = OUTMODELS / f"H{H}"; mdir.mkdir(parents=True, exist_ok=True)

        bundles = {}
        for nm in args.models:
            logging.info(f"  fitting {nm} (unweighted)")
            if nm == "map_only":
                bundles[nm] = fit_map_only(dstr)
            elif nm == "trend_lr":
                bundles[nm] = fit_trend_lr(dstr)
            elif nm == "xgboost":
                bundles[nm] = fit_xgboost(dstr, dsva, mdir)
            elif nm == "sequence":
                bundles[nm] = fit_sequence(dstr, dsva, mdir)
            (mdir / nm).mkdir(parents=True, exist_ok=True)
            with open(mdir / nm / "bundle.json", "w") as f:
                json.dump(bundles[nm], f, indent=2)

        with open(mdir / "model_manifest.json", "w") as f:
            json.dump({"horizon": H, "task": spec.__dict__, "class_weighting": "none",
                       "trained": ts, "models": list(bundles)}, f, indent=2)

        thr, detail = freeze_thresholds(dsva, mdir, list(bundles))
        with open(mdir / "thresholds.json", "w") as f:
            json.dump(thr, f, indent=2)
        with open(mdir / "threshold_selection_val.json", "w") as f:
            json.dump(detail, f, indent=2)
        logging.info(f"  thresholds (VAL, target_sens={TARGET_SENS}): {thr}")
        if torch_avail():
            import torch; torch.cuda.empty_cache()
    logging.info("BSPC horizon training done")


def torch_avail():
    try:
        import torch; return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
