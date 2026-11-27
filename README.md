# Intraoperative hypotension prediction and alarm burden

Analysis code for *Model complexity and alarm burden in intraoperative hypotension prediction: a two-cohort study*. Models were developed on VitalDB. The MOVER evaluation is exploratory and post hoc because external results had been examined before the primary analysis choices were finalized.

## Analysis entry points

| Stage | Source |
| --- | --- |
| VitalDB preprocessing and selection | `scripts/L1_rebuild_vitaldb.py` and `src/adapters/vitaldb.py` |
| VitalDB splitting, training and internal evaluation | `scripts/L2_split_and_freeze.py`, `scripts/L3_train.py`, `scripts/L4_internal_eval.py` |
| MOVER release to intermediate tables | `mover_preprocessing/phase0c/` |
| Historical MOVER S5 cohort selection | `mover_preprocessing/s5_cohort_gate/` |
| Horizon-specific model training | [Training script](external_validation/bspc/02_code/bspc_02_train_horizons.py) |
| Internal alarm evaluation and burden-matched analysis | [Local evaluation](external_validation/bspc/02_code/bspc_03_local_eval.py), [burden-matched analysis](external_validation/bspc/02_code/burden_matched/bspc_04_local_burden_matched.py) |
| External validation, recalibration and alarm evaluation | [Recorded host driver](external_validation/bspc/04_host_package/bspc_host_run.py), [v3 host driver](external_validation/bspc/04_host_package/bspc_host_run_v3.py) |
| Follow-up H5 verification | [H5 re-export](external_validation/bspc/04_host_package/run_h5_primary_reexport.py), [November Air adapter](external_validation/air_local_adapter_v3_20261116/run_local_v3.py) |
| Event labels, windows and alarm matching | `src/common/events.py` and the alarm evaluators under `src/common/` |

## Data and environment

Obtain VitalDB and MOVER through their respective repositories and follow their data-use terms. This repository contains source code, example configuration and synthetic test generators. The editorial materials provide original protocols and additional verification records separately. Patient-level data, frozen weights and stored prediction fixtures are excluded here.

Use a compatible Python environment. The archived `requirements-lock.txt` records the historical runtime, including a CUDA-specific PyTorch pin. For the synthetic checks below, use a compatible local install of NumPy, pandas, SciPy, scikit-learn, XGBoost, PyTorch, statsmodels, PyArrow, PyYAML and pytest. The frozen-inference test can skip when its optional artifacts are absent.

```sh
python -m pytest tests/ -q
phase="$PWD/mover_preprocessing/phase0c"
test_workspace=$(mktemp -d)
(cd "$test_workspace" && bash "$phase/tests/run_fixture_test.sh")
```

For authorized data runs, copy the appropriate example configuration to `paths.yaml` and set local paths. Several archived scripts contain path placeholders. For the historical MOVER S5 screen, stage the recovered `01_prepare_mover.py` under `scripts/` and `adapters_mover.py` as `src/adapters/mover.py` in a separate working copy. Use the recovered S5 configuration template with the Phase0c output tables. The generic root-level MOVER preparation code reflects a permissive variant and did not produce the historical S5 counts.

Phase0c yielded the prescreening set of 11,251 MOVER cases in 8,750 patients, with at least one finite MAP value per case. The subsequent S5 gate retained 10,297 cases in 8,084 patients. The complete independent Phase0b execution log is unavailable, and the archived code has not been used to reproduce the real MOVER analysis end to end. The included code and synthetic checks document the implementation and its boundaries.
