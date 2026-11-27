# -*- coding: utf-8 -*-
"""
models.py | Topic 1 (1015_v1) | The four frozen models + feature construction.

Models (all consume the SAME 20-min MAP+HR window; NO drugs in main analysis):
  1. map_only  : risk = -current_MAP, mapped to probability by train-set logistic.
  2. trend_lr  : logistic regression on hand features (current MAP, 5-min slope,
                 MAP mean/std/min, current HR, HR trend).
  3. xgboost   : XGBoost on base features + 5/10/20-min window statistics.
  4. sequence  : small Transformer encoder on the (MAP,HR) sequence.

Every model exposes predict_proba(windows)->prob so inference is identical at both
centers. Feature scalers are FROZEN from the VitalDB training set.
"""
from __future__ import annotations
import numpy as np

# ------------------------- feature builders -------------------------

def _safe_slope(y):
    x = np.arange(len(y), dtype=float)
    if len(y) < 2 or np.allclose(y, y[0]):
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def trend_features(X_map, X_hr):
    """Hand features for trend_lr. X_map/X_hr: (window,) arrays (already valid)."""
    m = np.asarray(X_map, dtype=float); h = np.asarray(X_hr, dtype=float)
    return np.array([
        m[-1],                       # current MAP
        _safe_slope(m[-5:]),         # recent 5-min slope
        m.mean(), m.std(), m.min(),  # window MAP stats
        h[-1],                       # current HR
        _safe_slope(h[-5:]),         # recent HR trend
    ], dtype=float)


def xgb_features(X_map, X_hr):
    """Base trend features + multi-horizon window statistics (5/10/20 min)."""
    m = np.asarray(X_map, dtype=float); h = np.asarray(X_hr, dtype=float)
    feats = list(trend_features(m, h))
    for w in (5, 10, 20):
        mm = m[-w:]; hh = h[-w:]
        feats += [mm.mean(), mm.std(), mm.min(), mm.max(), _safe_slope(mm),
                  hh.mean(), hh.std(), _safe_slope(hh)]
    return np.array(feats, dtype=float)


# ---- vectorized batch builders (identical output, no per-window Python loop) ----

def _slope_batch(Y):
    """Least-squares slope over axis=1 for each row of Y (N, k), with the SAME
    degenerate guard as _safe_slope: slope=0 when k<2 or all values equal row[0]."""
    Y = np.asarray(Y, dtype=float)
    n, k = Y.shape
    if k < 2:
        return np.zeros(n)
    x = np.arange(k, dtype=float)
    xc = x - x.mean()
    denom = (xc * xc).sum()
    yc = Y - Y.mean(axis=1, keepdims=True)
    slope = (yc * xc).sum(axis=1) / denom
    const = np.all(np.isclose(Y, Y[:, :1]), axis=1)
    slope[const] = 0.0
    return slope


def trend_features_batch(X_map, X_hr):
    """Batched trend_features. X_map/X_hr: (N, T). Returns (N, 7)."""
    m = np.asarray(X_map, dtype=float); h = np.asarray(X_hr, dtype=float)
    return np.column_stack([
        m[:, -1],
        _slope_batch(m[:, -5:]),
        m.mean(axis=1), m.std(axis=1), m.min(axis=1),
        h[:, -1],
        _slope_batch(h[:, -5:]),
    ])


def xgb_features_batch(X_map, X_hr):
    """Batched xgb_features. X_map/X_hr: (N, T). Returns (N, 31)."""
    m = np.asarray(X_map, dtype=float); h = np.asarray(X_hr, dtype=float)
    cols = [trend_features_batch(m, h)]
    for w in (5, 10, 20):
        mm = m[:, -w:]; hh = h[:, -w:]
        cols.append(np.column_stack([
            mm.mean(axis=1), mm.std(axis=1), mm.min(axis=1), mm.max(axis=1), _slope_batch(mm),
            hh.mean(axis=1), hh.std(axis=1), _slope_batch(hh),
        ]))
    return np.column_stack(cols)


# ------------------------- sequence model (torch) -------------------------

def build_sequence_model(input_dim=2, d_model=64, nhead=4, nlayers=2, dropout=0.2):
    import torch, torch.nn as nn

    class PosEnc(nn.Module):
        def __init__(self, d_model, max_len=64):
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            pos = torch.arange(0, max_len).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x):
            return x + self.pe[:, : x.size(1)]

    class SeqModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Linear(input_dim, d_model)
            self.pos = PosEnc(d_model)
            layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=128,
                                               dropout=dropout, batch_first=True)
            self.enc = nn.TransformerEncoder(layer, nlayers)
            self.head = nn.Sequential(nn.Linear(d_model, 32), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(32, 1))

        def forward(self, x):            # x: (B, T, input_dim)
            h = self.enc(self.pos(self.embed(x)))
            return self.head(h.mean(dim=1)).squeeze(-1)   # mean-pool (consistent)

    return SeqModel()
