# How evaluation design inflates the accuracy of wrist-based stress detection

Code, derived data and results for the manuscript "How Evaluation Design Inflates the Accuracy of
Wrist-Based Stress Detection: An Audit and Leakage-Controlled Re-Evaluation on WESAD" (N. AlRomaih,
King Saud University).

The study audits the evaluation designs of WESAD studies that report high accuracy with wrist
signals or EDA (`results/design_audit_notes.md`). It then measures each audited design choice
under controlled conditions:
- a 2×2×2 leakage ablation built on one reference pipeline, based on Al-Nafjan & Aldayel (2024),
  Appl. Sci. 14(23), 10788;
- replays of the remaining design choices on the same data.

## Folders

- `code/` – all scripts (Python)
- `data_derived/` – clock offsets, window tables and raw EDA windows produced by the scripts
- `results/` – per-fold results and summary/statistics tables
- `figures/` – the six figures of the manuscript (file names follow the figure numbers)
- `figure_data/WESAD_figure_data.xlsx` – the numbers behind Figures 2–5 with grayscale Excel charts
- `logs/` – run logs

## Setup

Python 3.13 with NumPy 2.5, SciPy 1.18, pandas 3.0, scikit-learn 1.9 and matplotlib 3.11
(`pip install -r requirements.txt`). CPU only; seeds are fixed.

Download WESAD (Schmidt et al., 2018) and point the scripts to it:

    export WESAD_DIR=/path/to/WESAD      # folder that contains S2 ... S17

Only the raw files are used: `SX_E4_Data/EDA.csv`, `BVP.csv`, `ACC.csv`, `TEMP.csv`,
`SX_quest.csv` and `SX_respiban.txt`. The synchronized `SX.pkl` files are not used by the
analysis; `label_check.py` reads them only to compare our labels with the official ones.
Run every script from one working folder that also holds the files from `data_derived/`
(the scripts read and write in the current folder).

## Labels and clock alignment

`SX_quest.csv` is timed from the start of the chest device, so the condition times have to be
moved to the E4 clock. The offset is first taken from the two device start times and then
refined by cross-correlating the accelerometer magnitude of both devices over the first 15 min
of the chest recording (±120 s search). The two estimates agree within 4 s for all participants
(median 1.3 s). `label_check.py` compares the result with the official `SX.pkl` files: the
alignment agrees within 0.21 s for every participant (mean 0.07 s), but the official condition
labels start exactly 10 s later and end 10 s earlier than the `SX_quest.csv` times, so 59 of 550
non-overlapping windows (20 stress) reach up to 10 s beyond the official labels
(see `boundary_sens.py`). Stress = TSST; non-stress = baseline + amusement; meditation is excluded.
Windows are 60 s and must lie completely inside one condition.

## Order of the scripts

| Step | Script | Writes |
| --- | --- | --- |
| chest start time and accelerometer | `extract_chest.py <dir> <subject> <bytes>` | `SX_chest.json`, `SX_rm32.npy` |
| clock offsets | `sync_all.py` | `offsets.json` |
| windows + features F1, F3, F4 | `prep.py` | `windows_ov50.csv`, `windows_ov0.csv`, `raw_*.npy` |
| leakage ablation (P1–P8) | `run.py ov50`, `run.py ov0` | `results_ov*.csv`, `importance_ov*.csv` |
| statistics | `analyze.py` | `summary.csv`, `effects.csv`, `tests.csv`, … |
| normalization (early / settled calibration) | `norm_run.py ov0`, `norm_run.py ov0 late` (same for ov50) | `norm_results_*.csv` |
| normalization statistics | `norm_analyze.py`, `late_analyze.py` | `norm_*.csv`, `late_*.csv` |
| temperature + EDA band features | `ext_prep.py` | `windows_ov*_ext.csv` |
| secondary analysis (P8 only) | `ext_run.py ov0`, `ext_session.py` | `ext_results_ov0.csv`, `ext_session_ov0.csv`, `ext_importance_ov0.csv` |
| secondary statistics | `ext_analyze.py ov0`, `ext_prf.py` | `ext_*_tests_ov0.csv`, `ext_results_ov0_prf.csv`, `ext_prf_summary.csv` |
| precision check | `check_precision.py` | prints the comparison |
| figures | `fig0_protocol.py`, `figures.py`, `fig_prf.py`, then `fig23_update.py` | figure PNGs |

`sync_probe.py` is the single-subject version of the alignment that was used to check the
method before running `sync_all.py`. `fig3.py` makes the earlier normalization plot without the
temperature model; `fig23_update.py` replaces it and the per-participant plot.

Run times on two CPU cores: `run.py` about 11 min (ov0) and 17 min (ov50), `norm_run.py`
6–12 min per call, `ext_run.py` about 40 min.

## Figures in the manuscript

| Figure | Script | File |
| --- | --- | --- |
| 1 Study protocol | `fig0_protocol.py` | `Figure1_study_protocol.png` |
| 2 Macro-F1 across P1–P8 | `figures.py` (`fig1_protocols.png`) | `Figure2_protocols.png` |
| 3 Accuracy, recall, precision, macro-F1 (bars + data table) | `fig_prf.py` | `Figure3_accuracy_recall_precision.png` |
| 4 Per-participant macro-F1 | `fig23_update.py` (`fig2_subjects.png`) | `Figure4_participants.png` |
| 5 Normalization | `fig23_update.py` (`fig3_normalization.png`) | `Figure5_normalization.png` |
| 6 Reported vs. replayed vs. held-out accuracy | `fig6_compare.py` | `Figure6_comparison.png` |

## Notes and deviations from the original pipeline

- The autoencoder is a scikit-learn `MLPRegressor` with tanh in all layers (the original used
  LeakyReLU/sigmoid); permutation importance is used instead of SHAP.
- The EDA filter runs at the native 4 Hz (the original paper reports 160 Hz).
- 1,077 windows (322 stress) at 50% overlap, against 1,313 (332 stress) in the original.
- RMSSD from wrist BVP is very high (median about 224 ms), so beat detection is noisy; mean
  heart rate is the reliable heart-rate feature.
- The settled calibration (last 5 min of baseline) was chosen after the early placement
  failed, and the temperature/EDA-band/HGB/MLP analysis was added later; both are reported as
  post hoc / exploratory in the paper.
- Precision was not stored in the first runs. `ext_prf.py` recovers it exactly from recall,
  balanced accuracy and the class counts of each fold, and `check_precision.py` confirms this
  against `precision_score` (identical on 90 folds). `run.py` now also stores precision.
- Precision is set to 0 when a participant has no window predicted as stress, as in the paper
  (column `no_stress_pred` in `ext_results_ov0_prf.csv`). Without calibration this happens for
  S14 with RF in every feature set and with HGB for F4+T+B. The first version of
  `ext_prf_summary.csv` skipped these folds instead (e.g. F4/RF precision 86.3% instead of
  80.5%); it has been regenerated.
- `results/Table_A1_precision_recall_P8.csv` holds the exact values plotted in Figure 3.

## Result columns

Per-fold files: overlap, split, prep (or norm), fold (seed or held-out participant), fset, clf,
param (tuned hyperparameters), n_test, acc, f1 (macro), bacc, rec_stress, auc
(`*_prf.csv` files add prec_stress).

## Additional analyses

Run from the same working folder as the other scripts, after `run.py`, `norm_run.py ov0 late` and
`prep.py`. Outputs are in `results/revision/` (the two HRV window tables are in `data_derived/`).

| Question | Script | Output | Numbers used in the paper |
| --- | --- | --- | --- |
| Per-window predictions (needed below) | `winpred.py p8`, `winpred.py late` | `winpred_p8.csv`, `winpred_late.csv` | reproduces the stored per-fold macro-F1 exactly (max diff 0) |
| Uncertainty of the leakage effects | `boot_effects.py` | `effects_ci.csv`, `effects_tests.csv` | split +13.0 (95% CI 5.4–20.5), SMOTE +4.2 (3.2–5.4), overlap +1.6 (0.8–2.4), total +18.5 (10.9–26.2); LOSO SMOTE p = 0.013, r = 0.72; LOSO overlap p = 0.52 |
| Does calibration only help rest windows near the reference? | `calib_check.py` | `calib_check.csv`, `calib_check_summary.csv` | gain +6.8 (all), +7.0 (stress vs amusement only), +5.7 (5-min gap); F4 87.1 → 86.6 on stress vs amusement |
| Artifact-corrected HRV, mean-HR-only model, motion check | `hrv_clean.py`, `hrv_run.py` | `windows_ov*_hrv.csv`, `hrv_results_ov0.csv`, `hrv_sensitivity_macroF1.csv`, `hrv_by_condition.csv` | cleaned RMSSD 75/82/57 ms (base/amusement/stress); HRV missing 21/21/79%; mean HR only 84.6%; corrected F4 85.1%; motion only 62.5% |
| Labels vs the official `SX.pkl` labels | `label_check.py` (also reads `SX.pkl` and `SX_respiban.txt`) | `label_check_subjects.csv`, `label_check_windows.csv` | alignment within 0.21 s; official labels 10 s shorter at each end; 491 of 550 ov0 windows (1,001 of 1,077 ov50) fully inside the official labels |
| P8 without windows that reach beyond the official labels | `boundary_sens.py` (after `label_check.py`) | `boundary_sens.csv` | macro-F1 change −1.1 to +6.0 points (F4: −0.6 to +3.0); ranking F4 > F3 > F1 unchanged |
| Pooled precision/recall, zero-prediction cases, oracle threshold | `thresh_pooled.py` | `thresh_pooled.csv` | F4 pooled recall 81.8–87.9%, precision 70.1–77.1%; 1 of 60 zero-prediction cases; oracle macro-F1 93.2% (F4), 78.9% (F1), 86.6% (F3) |
| PyTorch LeakyReLU/sigmoid autoencoder sensitivity check | `ae_pytorch_check.py` (requires `torch`) | `torch_ae_P1_results.csv`, `torch_ae_P8_results.csv` | reconstruction R² 0.997 (ov50) / 0.994 (ov0 train folds); P8 macro-F1 52.5% (KNN), 56.0% (RF), 59.6% (SVM), 59.4% (LR); P1 macro-F1 74.0–79.3% (below statistical features for KNN, RF, SVM) |
| Non-stress false-positive rate (Base vs Fun) | `fpr_by_condition.py` | `fpr_base_vs_fun_p8.csv`, `fpr_base_vs_fun_calib.csv` | P8 FPR: F1 22.7/25.0%, F2 31.2/38.1%, F3 14.8/17.8%, F4 15.3/8.3% (Base/Fun); settled calibration on F4: Base 15.2 → 8.9%, Fun 7.8 → 10.6% |
| Motion-residualized F4 check (`acc_sd`) | `motion_residualize.py` | `motion_residualized_f4.csv` | P8 mean macro-F1 82.8% (AUC 0.93) vs 83.9% (AUC 0.96) raw; SVM 85.5%, RF 85.4%, KNN 84.2%, LR 76.3% |

Notes:
- Bootstrap: 2,000 resamples of participants (LOSO) and seeds (random splits).
- Corrected HRV: peak prominence ≥ 0.3 SD of the band-passed BVP, IBIs 0.33–1.5 s and within
  20% of the window median, SDNN/RMSSD only if accepted beats cover ≥ 60% of the window;
  missing values are imputed with the training-fold median. The corrected HRV is used only as a
  sensitivity analysis, because its missingness is associated with the stress condition.
- Motion: SD of the E4 accelerometer magnitude (in g) per window.
- The oracle threshold uses the test labels and is not a deployable result.
- A second dataset was not tested.

## Changes in v2

- `ext_prf.py`: stress precision is 0 (not missing) for participants with no predicted stress
  window, matching the paper; `ext_results_ov0_prf.csv` gains the column `no_stress_pred`, and
  `ext_prf_summary.csv` was regenerated (only the precision of the affected cells changes).
- `hrv_clean.py`: default data folder is now `WESAD` like the other scripts.
- New `label_check.py` and `boundary_sens.py` with their outputs in `results/revision/`.
- The description of the clock alignment above now matches `sync_all.py`.

## Changes in v3 (design-audit version)

- New `replay.py` (R1–R5) and `replay_r1b.py`, with output in `results/revision/replay_results_all.csv`.
  They replay each audited design choice on the same data (Table 6 of the paper):
  - R1/R1b: 0.25-s samples (EDA; EDA + TEMP + BVP) and 10-s windows; random split vs. LOSO vs. within-person split.
  - R2: per-participant min–max over the whole session under LOSO.
  - R3: forward feature selection scored on the LOSO test folds vs. nested selection.
  - R4: stress vs. baseline only.
  - R5: within-person random 80:20 split of 60-s windows.
  - KNN (k = 5), RF (300 trees) and SVM (RBF, C = 1) without tuning (Table S2); `replay_eren.py` adds the
    1 s-shift replay of Eren & Navruz (2022) with KNN and a five-hidden-layer network. Reference: the same records, features and
    classifier under LOSO with training-only scaling.
- New `replay_clf.py` (Table S2): repeats the replays with SVM (RBF, C = 1) and fills the RF cells, output in
  `results/revision/replay_results_clf.csv`. Every leaky design raised accuracy for KNN, RF and SVM (3.6–40.5 points);
  removing amusement changed it by −2.4 to +2.1 points.
- New `fig6_compare.py` (Figure 6): accuracy reported by each audited study, our replay of its
  design, and the same data with the test participant held out (values in Supplementary Table S1).
- New `results/design_audit_notes.md`: coding notes for the audited studies (Table 1 of the paper).

## v3 update (29 Nov 2026)
- The temperature, EDA spectral and HGB/MLP analyses are presented in the paper as a "further analysis" (Section 4.9,
  Table 7) that checks whether additional wrist signals or classifiers would change the conclusions (`ext_*`).
- Replays are now Section 4.8 and Table 6 of the paper.
- `results/revision/pooled_f1_p8.csv`: macro-F1 pooled over all windows under P8 with participant-bootstrap intervals (Table S3).
- Figure 6 marks the assumed split (Al-Nafjan & Aldayel) and the five-class study (Almadhor).

## Changes in v4 (December 2026)

New scripts (outputs in `results/revision/`, logs in `logs/`):

| Script | Output | What it does |
| --- | --- | --- |
| `realtest.py ov50`, `realtest.py ov0` | `results_ov*_realtest.csv` | P1, P2, P5 and P6 scored on all test windows (as `run.py`) and on real windows only. With SMOTE before the split, the test sets also contain synthetic windows. |
| `prep_split.py ov50`, `prep_split.py ov0` | `results_ov*_prepsplit.csv` | pre-split scaling and pre-split SMOTE separately (scaler on all windows + SMOTE on train; SMOTE on all windows + scaler on train) |
| `effects_revision.py` | `effects_revision.csv` | leakage effects as in the paper, with pooled LOSO metrics, on real test windows only, and with scaling and SMOTE separated; bootstrap CIs |
| `ci_exploratory.py` | `ci_exploratory.csv` | participant-bootstrap CIs for the exploratory effects (calibration, temperature, heart rate) |
| `replay_matched.py` | `replay_results_matched.csv` | replays on each study's own task: stress vs. baseline with a 1 s shift (Hosseini et al.), five classes (Almadhor et al.), four classes within person (Indikawati & Winiarti), 70:30 split with temperature ± ACC (Li & Liu), segment length and model picked on the test results vs. nested (Ali et al.) |
| `fig6_compare.py` (updated) | `Figure6_comparison.png`, `Figure6_values.csv` | Figure 6 with all ten replayable studies; y-axis from 0 |

`run_common.py` holds the functions from `run.py` that `realtest.py` and `prep_split.py` need.

Main numbers:
- `realtest.py`: the `test=all` rows reproduce `results_ov0.csv` exactly. For ov50, the F1, F3 and F4 rows are identical; the AE rows differ by up to 0.2 points on average, because the MLP autoencoder is not exactly repeatable between runs.
- `effects_revision.csv`, pooled LOSO with real test windows: split +10.3 (95% CI 3.0–16.7), pre-split +1.7 (1.4–2.1), overlap +1.7 (1.0–2.5), total +13.4 (6.3–19.7). Pre-split scaling alone +0.1 (−0.0–0.2), SMOTE alone +1.7 (1.3–2.1).
- `replay_results_matched.csv`: five classes 98.1% (design) vs. 34.3% (LOSO); four classes 97.3% vs. 35.4%; always predicting baseline gives 38.6%.

Run times on two CPU cores: `realtest.py` 42 min (ov50) and 11 min (ov0), `prep_split.py` 33 and 18 min, `replay_matched.py` about 40 min.
