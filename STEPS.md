# Analysis steps for the two-cohort hypotension study

This guide maps the study’s reported results to the public source code, required inputs and expected outputs. The November 16 verification compared selected strict H5 MOVER aggregates with historical results using frozen models. A complete run from the two original database releases through all manuscript tables and figures has not been verified. The external evaluation is exploratory and post hoc.

## Set up the analysis environment

Run commands from the repository root unless a block specifies another directory. Obtain [VitalDB](https://vitaldb.net) and [MOVER](https://mover.ics.uci.edu) under their respective access terms. Run MOVER steps in an authorized environment and keep case-level tables, window datasets and predictions there.

Use a Python environment with the analysis dependencies listed in [requirements-lock.txt](requirements-lock.txt), plus `pytest` for tests, `vitaldb` for VitalDB preprocessing, and Matplotlib for plotting. The lock records the historical runtime and includes a CUDA-specific PyTorch pin. Use a compatible build for your platform and record the environment used. The public repository does not include the database archives, historical datasets, frozen weights or stored predictions. For comparison with reported values, use the historical inputs and frozen artifacts where available. Retraining produces a new run whose agreement needs to be checked.

### Run checks on synthetic inputs

```sh
python -m pytest tests/ -q
phase="$PWD/mover_preprocessing/phase0c"
test_workspace=$(mktemp -d)
(cd "$test_workspace" && bash "$phase/tests/run_fixture_test.sh")
```

The optional frozen-inference test skips when its stored fixtures are absent. These checks exercise code behavior and do not validate the reported cohort results.

## 1. Prepare VitalDB and evaluate the internal test set

Set `VITALDB_ROOT` in [the VitalDB adapter](src/adapters/vitaldb.py) in a local working copy to point to your authorized dataset directory. The rebuild reads this setting directly.

```sh
python scripts/L1_rebuild_vitaldb.py
python scripts/L2_split_and_freeze.py
python scripts/L3_train.py
python scripts/L4_internal_eval.py
```

The first two steps write minute and case tables and the patient split under `data/`. Compare cohort flow with SF1 and S5 (6,388 starting cases and 3,122 eligible cases in 3,031 patients). The held-out test split contains 454 patients and 62,770 eligible windows. The L3/L4 steps generate and evaluate the initial frozen model family. For a historical comparison with existing model files, retain those files and run L4 against the appropriate historical input rather than overwriting them with L3 outputs.

For the horizon-specific unweighted analysis, train the 5-, 10- and 15-minute bundles, then run the internal assessment and matched-burden analysis. The first command creates new bundles in `external_validation/models_by_horizon/`. The main internal evaluation also uses the earlier H5 bundles under `models/` for the weighted comparison.

```sh
python external_validation/train_horizon_models.py --horizons 5 10 15
python external_validation/evaluate_internal.py --horizons 5 10 15
python external_validation/evaluate_matched_burden.py --horizons 5 10 15
```

Look under `outputs/internal_validation/tables/` for the alarm-budget table, calibration table and matched-burden curves. The [internal plotting script](external_validation/plot_results.py) consumes internal result tables. It produces internal diagnostic plots; it is not a one-command generator for the submitted multi-panel Fig. 1 or Fig. 2.

## 2. Prepare MOVER and check S5 and SF1 counts

1. Under [Phase0c](mover_preprocessing/phase0c/), copy `config/paths.example.yaml` to `config/paths.yaml` and supply paths to the authorized flowsheet and EMR archives. Run `bash run_all.sh` from the Phase0c directory. Use the resulting `mover_signal_minutes.parquet` and `mover_case_covariates.csv` under the configured output directory’s `new_bundle/`. The [recovered earlier producer](mover_preprocessing/phase0c/ACTUAL_PREVIOUS_TRANSFER_PRODUCER.py) documents the prior conversion. The full independent Phase0b execution log was unavailable.
2. In a separate working copy of the repository, stage the recovered S5 screen so its imports resolve. Copy the S5 configuration and set its two MOVER input paths to the Phase0c outputs. Use a new output directory within the authorized environment.

   ```sh
   gate=mover_preprocessing/s5_cohort_gate
   cp "$gate/01_prepare_mover.py" scripts/01_prepare_mover.py
   cp "$gate/adapters_mover.py" src/adapters/mover.py
   cp "$gate/paths.yaml" config/paths.yaml
   # Set the two input paths and output_dir in config/paths.yaml before continuing.
   python scripts/01_prepare_mover.py config/paths.yaml
   ```

3. Compare the screening counts with S5 and SF1. Phase0c supplied 11,251 cases in 8,750 patients with at least one finite MAP value. S5 excluded 954 cases and retained 10,297 cases in 8,084 patients. Apply the study’s disclosure rules to any shared exclusion counts. The original generic `scripts/01_prepare_mover.py` reflects a permissive variant.
4. Build the adaptation and test windows with `python scripts/02_split_and_windows.py config/paths.yaml`. This writes `mover_datasets.pkl` and `split_summary_mover.json` in the configured output directory. The reported H5 test set contains 1,433,892 eligible windows from 5,977 window-contributing patients. Check patient membership and counts against the historical split if those artifacts are available; matching totals alone does not establish membership or window identity.

## 3. Evaluate external results for Tables 1–2 and Figures 1–2

Run the [historical external driver](external_validation/evaluate_external_historical.py) against the authorized MOVER dataset and frozen bundles for a historical comparison. Use the [updated driver](external_validation/evaluate_external.py) when exporting the corrected R2 coefficient fields. Supply the earlier H5 bundles for the class-weighted comparison and the appropriate per-case minute arrays for relabeling longer horizons. The following example runs H5:

```sh
python external_validation/evaluate_external_historical.py \
  --datasets /authorized/path/mover_datasets.pkl \
  --models-by-horizon /authorized/path/models_by_horizon \
  --models_frozen /authorized/path/weighted_models \
  --horizons 5 --out outputs/external_h5
```

For Table 1, inspect `table_alarm_budget_mover.csv` and the corresponding VitalDB table. At H5 and a nominal cap of 1.5 extra alarms per label-evaluable hour, the reported MOVER detection rates were 58.6% for XGBoost and 56.2% for MAP-only. For Table 2 and Fig. 2, inspect the transport/calibration tables and use the zero-shot rows for the external comparison in Table 2. For Fig. 1, distinguish the budget-selected points from the matched-burden contrasts. The scripts expose the component analyses and tables; the exact submitted PDFs and every panel have not been regenerated from this public checkout.

## 4. Trace the supplementary and follow-up analyses

| Result | Entry point and required inputs |
| --- | --- |
| S2 VitalDB MAP summaries | [VitalDB MAP statistics](scripts/v10_vitaldb_map_stats.py) reads the development minute table. |
| S4 internal point estimates and intervals | [L4 internal evaluation](scripts/L4_internal_eval.py) documents the internal evaluation of the first frozen family. Use the [dated S4 bootstrap script](scripts/posthoc_analysis/posthoc_s4_unweighted_ci.py) for the November 16 unweighted XGBoost and Transformer intervals. It requires the historical VitalDB inputs and frozen bundles. Set `BJAN_1015_V1`, `BJAN_ISO_20261116` and optionally `BJAN_POSTHOC_OUT` as documented in the script. |
| S7 weighted versus unweighted comparisons and subsequent analyses | [Internal ablation](scripts/v11_unweighted_ablation.py) uses the frozen VitalDB split and initial model artifacts. [External addenda driver](scripts/v11_host_run.py) uses the authorized MOVER window dataset and weighted/unweighted bundles. Its command-line options identify those inputs. |
| S11 strict H5 aggregate check and R2 coefficient re-export | [H5 re-export](external_validation/reexport_h5_results.py) accepts `--datasets`, `--models-h5`, `--baseline-dir` and `--out`. Historical aggregate CSVs in the baseline directory are required for the comparison outputs. The external H5 runs write transport/calibration and 1.5/h alarm tables. |

The November 16 strict H5 check matched the selected primary integer counts and compared aggregate metrics at their saved precision or within CSV rounding. It did not cover all horizons or prove equivalence to every historical runtime path. The full MOVER analysis has not been rerun from the public archives, and the original historical R2 joint-intercept dump and L5 fixture are unavailable. The editorial attachment contains additional protocols, historical artifacts and aggregate verification records.
