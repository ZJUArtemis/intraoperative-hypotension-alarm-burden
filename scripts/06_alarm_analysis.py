# -*- coding: utf-8 -*-
"""
06_alarm_analysis.py | Topic 1 (1015_v1) | MOVER Stage M4b: event-level alarms.

Uses VitalDB-frozen thresholds (per model, from models/thresholds.json) on the Z
model, and the SAME numeric threshold on R1/R2 (plan Section 10). Reports event
detection, extra-alarm rate, PPV, lead time, with per-case decision-time
denominators. Writes alarm_metrics.csv (returnable).

Usage: python scripts/06_alarm_analysis.py config/paths.yaml
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd, yaml, pickle

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
sys.path.insert(0, str(SRC))
from common.alarms import simulate_alarms


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    out = Path(cfg.get("output_dir", "outputs"))
    models_dir = HERE.parent / cfg.get("models_dir", "models")
    proto = yaml.safe_load(open(HERE.parent / "config" / "protocol.yaml"))
    silence = proto["alarms"]["silence_min"]; mw = proto["alarms"]["match_window"]

    test = pd.read_parquet(out / "predictions_test_recal.parquet")
    with open(out / "mover_datasets.pkl", "rb") as f:
        ds_test = pickle.load(f)["test"]
    event_starts = ds_test["event_starts"]  # case_id -> event-start minutes
    thr = json.load(open(models_dir / "thresholds.json"))  # {model: threshold}

    # Drive off threshold keys (exact model names, which may contain underscores,
    # e.g. map_only / trend_lr) and the recalibration-strategy suffixes.
    rows = []
    for name in sorted(thr.keys()):
        t_frozen = thr[name]
        for strat in ("Z", "R1", "R2"):
            col = f"p_{name}_{strat}"
            if col not in test.columns:
                continue
            # aggregate alarm metrics across cases, summing counts; rates computed at end
            agg = {"n_decision_points": 0, "n_alarms": 0, "n_valid_alarms": 0,
                   "n_extra_alarms": 0, "n_detectable_events": 0, "n_detected_events": 0}
            lead_all = []
            for cid, g in test[test[col].notna()].groupby("case_id"):
                es = event_starts.get(cid, np.array([], dtype=int))
                res = simulate_alarms(g["t"].to_numpy(), g[col].to_numpy(),
                                      np.ones(len(g), bool), es, t_frozen,
                                      silence=silence, match_window=mw)
                for k in agg:
                    agg[k] += res[k]
                if not np.isnan(res["lead_time_median"]):
                    lead_all.append(res["lead_time_median"])
            dp = agg["n_decision_points"]
            hours = dp / 60.0 if dp else np.nan
            rows.append({
                "model": name, "strategy": strat, "threshold": t_frozen,
                "n_decision_points": dp, "evaluable_hours": hours,
                "event_detection_rate": (agg["n_detected_events"] / agg["n_detectable_events"])
                                         if agg["n_detectable_events"] else np.nan,
                "n_detectable_events": agg["n_detectable_events"],
                "extra_alarms_per_hour": agg["n_extra_alarms"] / hours if hours else np.nan,
                "total_alarms_per_hour": agg["n_alarms"] / hours if hours else np.nan,
                "alarm_ppv": agg["n_valid_alarms"] / agg["n_alarms"] if agg["n_alarms"] else np.nan,
                "lead_time_median_of_case_medians": float(np.median(lead_all)) if lead_all else np.nan,
            })
    pd.DataFrame(rows).to_csv(out / "alarm_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: 06_alarm_analysis.py config/paths.yaml"); sys.exit(2)
    main(sys.argv[1])
