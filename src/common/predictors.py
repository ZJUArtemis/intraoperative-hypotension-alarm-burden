# -*- coding: utf-8 -*-
"""
predictors.py | Topic 1 (1015_v1) | Center-agnostic frozen inference.

Loads a model bundle (json + weight files under models_dir) and produces
probabilities for a dataset dict (from common.windows.build_dataset). The SAME
code path runs locally (VitalDB internal eval) and on MOVER (external validation),
guaranteeing identical inference.
"""
from __future__ import annotations
import json
import numpy as np
from pathlib import Path
from .models import (trend_features, xgb_features, build_sequence_model,
                     trend_features_batch, xgb_features_batch)


def _feat_matrix(ds, fn):
    # Vectorized fast paths (identical output to the per-window builders).
    if fn is trend_features:
        return trend_features_batch(ds["X_map"], ds["X_hr"])
    if fn is xgb_features:
        return xgb_features_batch(ds["X_map"], ds["X_hr"])
    return np.stack([fn(xm, xh) for xm, xh in zip(ds["X_map"], ds["X_hr"])])


def load_bundle(models_dir, name):
    with open(Path(models_dir) / name / "bundle.json") as f:
        return json.load(f)


def predict(models_dir, name, bundle, ds):
    models_dir = Path(models_dir)
    kind = bundle["kind"]
    if kind == "map_only":
        from scipy.special import expit
        x = ds["X_map"][:, -1]
        return expit(bundle["coef"][0][0] * x + bundle["intercept"][0])
    if kind == "trend_lr":
        from scipy.special import expit
        X = _feat_matrix(ds, trend_features)
        Xs = (X - np.array(bundle["scaler_mean"])) / np.array(bundle["scaler_scale"])
        return expit(Xs @ np.array(bundle["coef"][0]) + bundle["intercept"][0])
    if kind == "xgboost":
        import xgboost as xgb
        clf = xgb.XGBClassifier(); clf.load_model(str(models_dir / bundle["model_file"]))
        return clf.predict_proba(_feat_matrix(ds, xgb_features))[:, 1]
    if kind == "sequence":
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = build_sequence_model(**bundle["arch"]).to(dev)
        model.load_state_dict(torch.load(str(models_dir / bundle["state_file"]), map_location=dev))
        model.eval()
        X = np.stack([ds["X_map"], ds["X_hr"]], -1).astype(np.float32)
        mean = np.asarray(bundle["seq_mean"], dtype=np.float32)
        std = np.asarray(bundle["seq_std"], dtype=np.float32)
        X = ((X - mean) / std).astype(np.float32)
        with torch.no_grad():
            return torch.sigmoid(model(torch.tensor(X).to(dev))).cpu().numpy()
    raise ValueError(f"unknown model kind {kind}")
