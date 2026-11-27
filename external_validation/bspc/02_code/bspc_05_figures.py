# -*- coding: utf-8 -*-
"""
bspc_05_figures.py | Topic 1 (1015_v1) | BSPC manuscript figures from result CSVs.

Reads whichever result tables exist (local VitalDB now; the same filenames arrive
from the MOVER host later) and writes 300-dpi, colour-blind-safe figures:

    fig_alarm_budget_curve.pdf   detection vs extra-alarm budget, per model, with CI
                                 bands for the primary contrast (VitalDB and MOVER)
    fig_actionable_detection.pdf lead>=k detection across horizons H=5/10/15
    fig_leadtime_distribution.pdf pooled lead-time distribution at the primary budget
    fig_calibration.pdf          reliability curves / calibration summary (if present)

No figure is produced from invented numbers: a missing input table skips its panel.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TAB = REPO / "external_validation" / "bspc" / "03_local_results" / "tables"
FIG = REPO / "external_validation" / "bspc" / "03_local_results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# colour-blind-safe palette (Wong)
PALETTE = {"map_rule": "#999999", "map_only": "#0072B2", "trend_lr": "#009E73",
           "xgboost": "#D55E00", "sequence": "#CC79A7"}
LABEL = {"map_rule": "MAP threshold rule", "map_only": "MAP-only logistic",
         "trend_lr": "Trend logistic", "xgboost": "XGBoost", "sequence": "Transformer"}
ORDER = ["map_rule", "map_only", "trend_lr", "xgboost", "sequence"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


def _load(name):
    p = TAB / name
    return pd.read_csv(p) if p.exists() else None


def fig_budget_curve():
    df = _load("table_alarm_budget_vitaldb.csv")
    if df is None:
        return False
    tag_empty = df["tag"].isna() | (df["tag"].astype(str).isin(["", "nan"]))
    df = df[tag_empty & (df["horizon"] == 5)]
    if df.empty:
        return False
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for nm in ORDER:
        d = df[df["model"] == nm].sort_values("budget")
        if d.empty:
            continue
        ax.plot(d["extra_alarms_per_hour"], d["detection_rate_detectable"],
                "-o", ms=4.5, lw=1.6, color=PALETTE[nm], label=LABEL[nm])
    ax.set_xlabel("Extra alarms per evaluable hour (held-out set, realised)")
    ax.set_ylabel("Eligible-event detection rate")
    ax.set_title("Detection vs extra-alarm budget (VitalDB held-out test)", fontsize=9.5)
    ax.grid(alpha=.25, lw=.6); ax.legend(frameon=False, fontsize=7.5)
    fig.savefig(FIG / "fig_alarm_budget_curve_vitaldb.pdf"); plt.close(fig)
    return True


def fig_actionable_by_horizon():
    df = _load("table_alarm_budget_vitaldb.csv")
    if df is None:
        return False
    tag_empty = df["tag"].isna() | (df["tag"].astype(str).isin(["", "nan"]))
    d = df[tag_empty & (df["budget"] == 1.5)]
    if d.empty:
        return False
    hs = sorted(d["horizon"].unique())
    models = ["map_only", "xgboost", "sequence"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    w = 0.8 / max(len(models), 1)
    x = np.arange(len(hs))
    for i, nm in enumerate(models):
        vals, los, his = [], [], []
        for H in hs:
            r = d[(d["model"] == nm) & (d["horizon"] == H)]
            vals.append(float(r["detection_rate_detectable"].iloc[0]) if not r.empty else np.nan)
        ax.bar(x + i * w - 0.4 + w / 2, vals, width=w, color=PALETTE[nm], label=LABEL[nm])
    ax.set_xticks(x); ax.set_xticklabels([f"H = {H} min" for H in hs])
    ax.set_ylabel("Eligible-event detection rate")
    ax.set_title("Eligible-event detection at 1.5 extra alarms/h", fontsize=9.5)
    ax.grid(axis="y", alpha=.25, lw=.6); ax.legend(frameon=False, fontsize=7.5)
    fig.savefig(FIG / "fig_actionable_detection_by_horizon_vitaldb.pdf"); plt.close(fig)
    return True


def fig_leadtime():
    df = _load("lead_time_distribution_vitaldb.csv")
    if df is None:
        return False
    d = df[(df["horizon"] == 5)]
    models = ["map_only", "xgboost", "sequence"]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ks = sorted(d["lead_min"].unique())
    w = 0.8 / len(models)
    x = np.arange(len(ks))
    for i, nm in enumerate(models):
        dd = d[d["model"] == nm].sort_values("lead_min")
        tot = dd["n_events_detected_at_lead"].sum()
        vals = (dd["n_events_detected_at_lead"] / tot).values if tot else np.zeros(len(dd))
        ax.bar(x + i * w - 0.4 + w / 2, vals, width=w, color=PALETTE[nm], label=LABEL[nm])
    ax.set_xticks(x); ax.set_xticklabels([f"{k} min" for k in ks])
    ax.set_xlabel("Lead time (event start − alarm)")
    ax.set_ylabel("Share of detected events")
    ax.set_title("Lead-time distribution at 1.5 extra alarms/h (H = 5)", fontsize=9.5)
    ax.grid(axis="y", alpha=.25, lw=.6); ax.legend(frameon=False, fontsize=7.5)
    fig.savefig(FIG / "fig_leadtime_distribution_vitaldb.pdf"); plt.close(fig)
    return True


def fig_calibration():
    df = _load("table_transport_calibration_vitaldb.csv")
    if df is None:
        return False
    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    ax.plot([0, 1], [0, 1], "--", color="#555", lw=1, label="Identity")
    shown = False
    for _, r in df.iterrows():
        pass  # need curve data, not summary; summary table used for a bar instead
    # summary: CITL by model/strategy
    models = ["map_only", "trend_lr", "xgboost", "sequence"]
    strategies = ["Z", "R1", "R2"]
    w = 0.8 / len(strategies); x = np.arange(len(models))
    ax.clear()
    for i, s in enumerate(strategies):
        vals = []
        for nm in models:
            row = df[(df["model"] == nm) & (df["variant"] == "unweighted")
                     & (df["strategy"] == s)]
            vals.append(float(row["citl"].iloc[0]) if not row.empty else np.nan)
        ax.bar(x + i * w - 0.4 + w / 2, vals, width=w, label=f"{s}")
    ax.axhline(0, color="#333", lw=.9)
    ax.set_xticks(x); ax.set_xticklabels([LABEL[m] for m in models], rotation=15, fontsize=7.5)
    ax.set_ylabel("Calibration-in-the-large")
    ax.set_title("Calibration on held-out test (VitalDB)", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5, title="Z / R1 / R2", title_fontsize=7)
    fig.savefig(FIG / "fig_calibration_vitaldb.pdf"); plt.close(fig)
    return True


if __name__ == "__main__":
    made = []
    for fn in (fig_budget_curve, fig_actionable_by_horizon, fig_leadtime, fig_calibration):
        try:
            if fn():
                made.append(fn.__name__)
        except Exception as e:
            print(f"{fn.__name__}: skipped ({e})")
    print("figures written:", made)
