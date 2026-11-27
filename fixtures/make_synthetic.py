# -*- coding: utf-8 -*-
"""
make_synthetic.py | Topic 1 (1015_v1) | Generate synthetic MOVER-format data so the
whole MOVER pipeline can be dry-run on a clean machine WITHOUT any real MOVER data.

Emits mover_signal_minutes.parquet + mover_case_covariates.csv in the Phase0c schema
(incl. sentinels: HR=0, SBP/DBP=-25, MAP=NaN gaps) under fixtures/.
"""
import numpy as np, pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
rng = np.random.default_rng(123)
N_CASES = 60
sig_rows, cov_rows = [], []

cidx = 0
for p in range(45):               # 45 patients, some with 2 cases
    ncase = 1 + (p % 3 == 0)
    for _ in range(ncase):
        cidx += 1
        dur = int(rng.integers(70, 240))
        base = rng.normal(80, 8)
        map_series = base + np.cumsum(rng.normal(0, 1.5, dur))
        # inject a few hypotension dips
        for _ in range(rng.integers(0, 4)):
            s = rng.integers(20, max(21, dur - 5)); L = rng.integers(2, 6)
            map_series[s:s + L] -= rng.uniform(18, 30)
        hr_series = rng.normal(70, 8, dur)
        # missingness + sentinels
        miss = rng.random(dur) < 0.12
        map_vals = map_series.copy(); map_vals[miss] = np.nan
        hr_vals = hr_series.copy()
        hr_sent = rng.random(dur) < 0.03
        hr_vals[hr_sent] = 0.0
        sbp = map_vals * 1.4; dbp = map_vals * 0.7
        sbp[miss] = -25.0; dbp[miss] = -25.0
        for i in range(dur):
            sig_rows.append((cidx, i + 1, map_vals[i], hr_vals[i], sbp[i], dbp[i]))
        cov_rows.append((cidx, 10000 + p, float(rng.integers(30, 85)),
                         float(rng.integers(0, 2)), 1.7, 70.0,
                         float(rng.integers(1, 5)), float(dur), 1.0, "No", np.nan))

sig = pd.DataFrame(sig_rows, columns=["case_idx", "min_offset", "MAP", "HR", "SBP", "DBP"])
cov = pd.DataFrame(cov_rows, columns=["case_idx", "patient_idx", "age", "sex_male",
                                      "height_m", "weight_kg", "asa", "duration_min",
                                      "general_anesthesia", "icu_admin_flag", "postop_icu_transfer"])
sig.to_parquet(HERE / "mover_signal_minutes.parquet", index=False)
cov.to_csv(HERE / "mover_case_covariates.csv", index=False)
print(f"wrote synthetic: {len(sig)} signal rows, {len(cov)} cases, {cov.patient_idx.nunique()} patients")
