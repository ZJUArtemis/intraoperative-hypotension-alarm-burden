# -*- coding: utf-8 -*-
"""
L6_integrate_results.py | Topic 1 (1015_v1) | Merge internal (VitalDB TEST) and
external (MOVER Z/R1/R2) results into the manuscript's master transportability
table + figures. READ-ONLY on all inputs; writes only under outputs/integrated/.

Inputs
  outputs/internal/performance_internal.csv            (L4, VitalDB TEST)
  outputs/internal/alarm_internal.csv                  (L4)
  outputs/internal/calibration_curve_internal.csv      (L4)
  mover_results/Topic1_MOVER_Return_1015_v1/performance.csv        (external)
  mover_results/Topic1_MOVER_Return_1015_v1/alarm_metrics.csv
  mover_results/Topic1_MOVER_Return_1015_v1/calibration_curve.csv

Outputs (outputs/integrated/)
  master_performance.csv       internal vs external(Z/R1/R2) one row per model/arm
  transportability_summary.csv AUROC drop + calibration shift + recalibration gain
  alarm_compare.csv            internal vs external alarm at frozen thresholds
  figures/transportability_auroc.png
  figures/calibration_recalibration.png
"""
import sys, json, logging
from datetime import datetime
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INT = ROOT / "outputs" / "internal"
EXT = ROOT / "mover_results" / "Topic1_MOVER_Return_1015_v1"
OUT = ROOT / "outputs" / "integrated"
FIG = OUT / "figures"
LOGDIR = ROOT / "outputs" / "logs"
for d in (OUT, FIG, LOGDIR):
    d.mkdir(parents=True, exist_ok=True)

MODELS = ["map_only", "trend_lr", "xgboost", "sequence"]


def fmt_ci(v, lo, hi, nd=3):
    if pd.isna(v):
        return ""
    if pd.isna(lo) or pd.isna(hi):
        return f"{v:.{nd}f}"
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def build_master(internal, external):
    """One row per (model, arm): arm in {internal, external_Z, external_R1, external_R2}."""
    rows = []
    for m in MODELS:
        ri = internal[internal.model == m].iloc[0]
        rows.append({
            "model": m, "arm": "internal_VitalDB", "n_windows": int(ri["n"]),
            "n_pos": int(ri["n_pos"]), "pos_rate": ri["pos_rate"],
            "auroc": ri["auroc"], "auroc_lo": ri["auroc_lo"], "auroc_hi": ri["auroc_hi"],
            "ap": ri["ap"], "ap_lo": ri["ap_lo"], "ap_hi": ri["ap_hi"],
            "brier": ri["brier"], "cal_slope": ri["cal_slope"],
            "cal_intercept": ri["cal_intercept"], "citl": ri["citl"],
        })
        for strat in ("Z", "R1", "R2"):
            re = external[(external.model == m) & (external.strategy == strat)].iloc[0]
            rows.append({
                "model": m, "arm": f"external_MOVER_{strat}", "n_windows": int(re["n"]),
                "n_pos": int(re["n_pos"]), "pos_rate": re["pos_rate"],
                "auroc": re["auroc"], "auroc_lo": re["auroc_lo"], "auroc_hi": re["auroc_hi"],
                "ap": re["ap"], "ap_lo": re["ap_lo"], "ap_hi": re["ap_hi"],
                "brier": re["brier"], "cal_slope": re["cal_slope"],
                "cal_intercept": re["cal_intercept"], "citl": re["citl"],
            })
    df = pd.DataFrame(rows)
    df["auroc_fmt"] = [fmt_ci(r.auroc, r.auroc_lo, r.auroc_hi) for r in df.itertuples()]
    df["ap_fmt"] = [fmt_ci(r.ap, r.ap_lo, r.ap_hi) for r in df.itertuples()]
    return df


def build_transportability(internal, external):
    """Per model: internal vs external-Z AUROC drop, calibration shift (CITL), and the
    recalibration recovery (Brier Z -> R1/R2, CITL Z -> R2)."""
    rows = []
    for m in MODELS:
        ri = internal[internal.model == m].iloc[0]
        ez = external[(external.model == m) & (external.strategy == "Z")].iloc[0]
        r1 = external[(external.model == m) & (external.strategy == "R1")].iloc[0]
        r2 = external[(external.model == m) & (external.strategy == "R2")].iloc[0]
        rows.append({
            "model": m,
            "auroc_internal": ri["auroc"], "auroc_external_Z": ez["auroc"],
            "auroc_drop": ri["auroc"] - ez["auroc"],
            "ap_internal": ri["ap"], "ap_external_Z": ez["ap"],
            "ap_drop": ri["ap"] - ez["ap"],
            "citl_internal": ri["citl"], "citl_external_Z": ez["citl"],
            "citl_external_R2": r2["citl"],
            "cal_slope_external_Z": ez["cal_slope"], "cal_slope_external_R2": r2["cal_slope"],
            "brier_external_Z": ez["brier"], "brier_external_R1": r1["brier"],
            "brier_external_R2": r2["brier"],
            "brier_recovery_R1_pct": 100 * (ez["brier"] - r1["brier"]) / ez["brier"],
            "brier_recovery_R2_pct": 100 * (ez["brier"] - r2["brier"]) / ez["brier"],
        })
    return pd.DataFrame(rows)


def build_alarm_compare(ai, ae):
    rows = []
    for m in MODELS:
        row = {"model": m}
        r = ai[ai.model == m].iloc[0]
        row["internal_detect_rate"] = r["event_detection_rate"]
        row["internal_extra_per_hr"] = r["extra_alarms_per_hour"]
        row["internal_ppv"] = r["alarm_ppv"]
        for strat in ("Z", "R1", "R2"):
            e = ae[(ae.model == m) & (ae.strategy == strat)]
            if len(e):
                e = e.iloc[0]
                row[f"ext_{strat}_detect_rate"] = e["event_detection_rate"]
                row[f"ext_{strat}_extra_per_hr"] = e["extra_alarms_per_hour"]
                row[f"ext_{strat}_ppv"] = e["alarm_ppv"]
        rows.append(row)
    return pd.DataFrame(rows)


def fig_transportability_auroc(master):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = np.arange(len(MODELS))
    w = 0.38
    for i, (arm, off, c, lab) in enumerate([
            ("internal_VitalDB", -w / 2, "#4C72B0", "Internal (VitalDB)"),
            ("external_MOVER_Z", w / 2, "#C44E52", "External (MOVER, zero-shot)")]):
        sub = master[master.arm == arm].set_index("model").loc[MODELS]
        err = np.vstack([sub["auroc"] - sub["auroc_lo"], sub["auroc_hi"] - sub["auroc"]])
        ax.bar(x + off, sub["auroc"], w, yerr=err, capsize=3, color=c, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("AUROC"); ax.set_ylim(0.70, 0.92)
    ax.set_title("Internal vs external AUROC (95% patient-clustered CI)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "transportability_auroc.png", dpi=300)
    plt.close(fig)


def fig_calibration(cc_int, cc_ext):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(MODELS), figsize=(4 * len(MODELS), 3.8), sharex=True, sharey=True)
    for ax, m in zip(axes, MODELS):
        ax.plot([0, 1], [0, 1], ls=":", c="gray", lw=1)
        ci = cc_int[cc_int.model == m].dropna(subset=["mean_pred", "obs_rate"])
        ax.plot(ci["mean_pred"], ci["obs_rate"], "-o", ms=4, c="#4C72B0", label="Internal")
        for strat, c in [("Z", "#C44E52"), ("R2", "#55A868")]:
            ce = cc_ext[(cc_ext.model == m) & (cc_ext.strategy == strat)].dropna(
                subset=["mean_pred", "obs_rate"])
            ax.plot(ce["mean_pred"], ce["obs_rate"], "-s", ms=4, c=c,
                    label=f"External {strat}")
        ax.set_title(m); ax.set_xlabel("Predicted"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    axes[0].set_ylabel("Observed")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Calibration: internal vs external zero-shot (Z) vs recalibrated (R2)")
    fig.tight_layout(); fig.savefig(FIG / "calibration_recalibration.png", dpi=300)
    plt.close(fig)


def main():
    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(LOGDIR / f"{ts}_L6_integrate.log"),
                                  logging.StreamHandler()])
    internal = pd.read_csv(INT / "performance_internal.csv")
    external = pd.read_csv(EXT / "performance.csv")
    ai = pd.read_csv(INT / "alarm_internal.csv")
    ae = pd.read_csv(EXT / "alarm_metrics.csv")
    cc_int = pd.read_csv(INT / "calibration_curve_internal.csv")
    cc_ext = pd.read_csv(EXT / "calibration_curve.csv")

    master = build_master(internal, external)
    master.to_csv(OUT / "master_performance.csv", index=False)
    logging.info("wrote master_performance.csv")

    transp = build_transportability(internal, external)
    transp.to_csv(OUT / "transportability_summary.csv", index=False)
    logging.info("wrote transportability_summary.csv")

    build_alarm_compare(ai, ae).to_csv(OUT / "alarm_compare.csv", index=False)
    logging.info("wrote alarm_compare.csv")

    fig_transportability_auroc(master)
    fig_calibration(cc_int, cc_ext)
    logging.info("wrote figures")

    # console summary
    logging.info("\n" + transp[["model", "auroc_internal", "auroc_external_Z",
                 "auroc_drop", "citl_external_Z", "citl_external_R2",
                 "brier_recovery_R2_pct"]].to_string(index=False))
    logging.info("L6 done")


if __name__ == "__main__":
    main()

