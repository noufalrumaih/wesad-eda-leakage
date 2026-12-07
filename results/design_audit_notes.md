# Design audit of high-accuracy WESAD studies: working draft (25 Nov 2026)

**Scope:** studies on WESAD that report ≥ 95% stress-detection accuracy using wrist (Empatica E4) signals or EDA as the only input.

**Coding:** R = stated in the paper; I = inferred from numbers the paper reports; NR = not reported; ✗ = contradictory statements in the paper.

**Leakage risk:**
- "possible": a leaky choice is stated, or the description is unclear in a way that permits leakage.
- "high": two or more leaky choices are stated.

## Coded from full text

| Study | Signals | Task | Windows | Split | Scaling / oversampling scope | Normalization source | Learned features fitted on | Reported | Leakage risk |
|---|---|---|---|---|---|---|---|---|---|
| Al-Nafjan & Aldayel 2024, Appl. Sci. | Wrist EDA (E4) | Stress vs. baseline + amusement | 60 s, 50% overlap (R) | 80:20 hold-out (R); random or by subject NR | SMOTE on full set before split (I: stress 332 → 981 = all non-stress windows) | NR | Autoencoder fitting data NR | 96.9% (statistical), 98.2% (autoencoder), KNN | Possible (SMOTE + overlap; split type NR) |
| Birkenmaier et al. 2026, Sensors 26:3451 | **Chest** EDA (RespiBAN, 20 Hz), not wrist | Stress vs. non-stress; amusement/meditation excluded per §2.1, but the class ratio implies they were included (✗) | 60 s, 50% overlap (R) | LOSO (R) | Scaler "fitted on the complete dataset" (§2.5.3) vs. "computed on the training fold" (§2.6) (✗); hyperparameter search "on the complete dataset prior to LOSO" vs. "exclusively on training-fold data" (✗) | NR | Supervised autoencoder (uses labels); per-fold retraining NR. **SCR peak threshold "conditioned on the experimental label (stress vs. non-stress)" (§2.4)**; whether it is applied to test subjects NR | 98.62% LOSO (KNN, hybrid) | High if the complete-data statements and the label-conditioned threshold apply to test folds |
| Hosseini et al. 2023, IEEE BIBM, pp. 1125–1131 | Wrist EDA (E4), upsampled to 8 Hz | **Stress vs. baseline only** (amusement excluded) | 60 s with a 0.25-s shift (≈99.6% overlap) (R) | LOSO (R; the abstract says "Leave-One-Out") | Per-subject min–max of features (Eq. 1) using each participant's whole recording, including the test participant's stress windows (I) | Whole session of each participant, test participant included (I) | Forward feature selection maximizing accuracy; selection inside the LOSO folds NR (5 features chosen) | 97.03% LOSO (AdaBoost); 85.3% before per-subject normalization, 94.7% after | High (session-level normalization of the test participant + feature selection on the evaluation metric; easier task) |
| Indikawati & Winiarti 2020, IOP Conf. Ser. Mater. Sci. Eng. 771:012028 | Wrist BVP (downsampled to 4 Hz), EDA, TEMP (E4); ACC excluded | 4 classes: baseline, stress, amusement, meditation | **No windows: each 0.25-s sample is one record** (≈12,000 per subject) (R) | **Subject-dependent**: one model per subject, random 60:40 split of that subject's samples, repeated 10× (R) | NR | NR | — | 88–99% per subject (random forest) | High for generalization claims (adjacent 0.25-s samples are near-identical across train/test; results are within-person by design) |
| Hasan et al. 2024, IEEE SPMB (Dec 2024) — DOI to add from IEEE Xplore | Wrist BVP, EDA, TEMP (E4); 6 statistics each | Stress vs. baseline + amusement | 10 s, non-overlapping (R); 30-s and 20-s also tried | Population: **random 80:20 split of windows** (R). Individual: same procedure within each subject (R) | z-score "before submitting to the classifiers"; fitted before or after split NR | — | Window size, hyperparameters (grid search, 5-fold CV) and the 9 SHAP-selected features chosen by test accuracy (I: 96.39% → 97.53% reported on the same test split) | Population 96.39% (18 features), 97.53% (9 features); individual 99.63% (mean of top 3 classifiers), XGBoost 99.24% | High (window-wise random split; window size and features selected on the reported test results; individual models are within-person by design) |
| Almadhor et al. 2023, Sensors 23:3984 | Wrist E4, several signals (not EDA-only despite the title) | 5 classes incl. transient, amusement, meditation | No windows; per-sample rows (I) | 75:25 split, method NR; 2 federated clients, relation to subjects NR | SMOTE + min-max **before** client and train/test split (R, Algorithm 1) | — | — | 99.1% (Discussion) vs. 86.82% (Abstract) (✗) | High (sample-level rows + pre-split SMOTE) |
| Li & Liu 2020, BMC Med. Inform. Decis. Mak. 20:285 | Wrist BVP, EDA, TEMP, ACC | Binary and 3-class | NR for wrist model | "Randomly scrambled … 7 to 3 ratio" (R) | NR | NR | — | 99.65% (with ACC), 97.62% (without) | Possible (random split of samples; windows NR) |
| Sah & Ghasemzadeh 2021, arXiv (for context; below the 95% threshold) | Wrist EDA (E4) | Stress vs. baseline | 60 s, 50% overlap (R) | 75:25 split (type NR), 10-fold CV; LOSO 85.4% | Per-subject min-max before segmentation and split (R) | Whole recording (I) | — | 90.9%; personalized up to 98.3% after adding target-subject samples | Possible (overlap + split; personalization test set unclear) |

## Full text received 29 Nov (coded in the addendum below)
1. **Eren, E.; Navruz, T.S. (2022)** "Stress Detection with Deep Learning Using BVP and EDA Signals." Proc. HORA 2022, Ankara, Turkey, 9–11 June 2022 (IEEE; paywalled). Reported 96.26% on WESAD E4 BVP + EDA. Mark "not assessed" if the PDF is unavailable.
   (Islam & Washington 2023, Appl. Sci. 13:12035, which cites it, is out of scope: chest EDA, STAI regression, subject-dependent.)

## Out of scope: chest signals only (mention in one sentence)
- Calvo et al. 2025 (RespiBAN, temporal 70/15/15 split, 99.8%)
- Hasan & Poudel 2024 (chest, 99.71%)
- Darwish et al. 2024 (medRxiv, chest ECG/EDA/RESP, 99.96%)
- Ghosh et al. 2022 (Biosensors, chest)

## Consequences for our manuscript
- Correct the description of [9]: the paper states an 80:20 hold-out but not whether it was random or by subject. Our P1 therefore assumes a window-level random split, consistent with the post-SMOTE window counts. Say this explicitly and neutrally.
- Correct [8]: chest EDA, not wrist. Remove it from the abstract's "wrist … above 97%" claim, or reword the claim.

## Final check (25 Nov 2026): additions
- **Added to Table 1:** Ali et al. 2025 (TEANet, arXiv:2503.12657). Wrist BVP; LOSO; 96.94% (96.93% elsewhere in the paper).
  - z-score scope not reported; amusement handling not reported.
  - Model variant and 30-s segment chosen by the reported LOSO results.
  - Risk: possible (selection on test results). Part of this result may reflect a genuinely better model; the manuscript says so.
- **Excluded:**
  - Xuanzhi et al. 2024 (BrainNet, *Front. Comput. Neurosci.*, 98.32%): device not stated. Its 85:15 split type is not stated, normalization is applied before the split, and it reports inconsistent accuracies (98.32 / 97.32 / 99.32).
  - Almadhor et al. 2025 (*Front. Bioeng. Biotechnol.*, 98%): chest signals; stratified row-level 70/15/15 split.
- **Cited as consistent subject-independent evidence:** Papamentzelopoulos & Nikoletseas 2026 (*Sensors* 26:6425): LOSO accuracy 75.7% with EDA, 84.4% fused.
- **Cited for the reported range:** EDA survey arXiv:2609.22622 (2026), WESAD unimodal EDA 65.9–98.6%.
- **Count is now 9 studies** (8 reporting ≥95% + Sah for comparison). All 8 used at least one design choice that lets test-participant information reach training, preprocessing or model selection.
## Addendum (29 Nov 2026): Eren & Navruz 2022 (HORA, doi 10.1109/HORA55278.2022.9799933), coded from the full text
- Signals/task: wrist BVP + EDA (labels from SX.pkl); stress vs. baseline, amusement excluded.
- Split: ✗ contradictory — LOGO (leave one participant out) stated, but an 80:20 train/test split and "a single training" are also described; per-fold results not reported.
- Windows: sliding window with 1 s shift; window length NR.
- Scaling: StandardScaler "applied to the training and test sets"; fitting scope NR.
- Model selection: loss function (Table I) and optimizer chosen by the reported accuracy (I).
- Result: 96.26% accuracy, 5-hidden-layer feed-forward network.
- Our nearest leakage-free value: stress vs. baseline with EDA + heart rate, LOSO 85.3–86.4% (KNN/RF/SVM).
- Effect on paper: audit now 10 studies, 9 at ≥95%; all 9 used at least one design choice that lets test-participant information reach training or model selection.
- Replay (29 Nov, replay_eren.py): 60 s windows, 1 s shift, F4, five-layer ReLU network: random 80:20 100.0%, LOSO 86.7% (KNN 100.0 / 85.8).
