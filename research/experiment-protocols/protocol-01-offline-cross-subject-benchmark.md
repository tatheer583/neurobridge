# Experiment Protocol 01 — Causal Cross-Subject Decoding, Alignment & Calibration Benchmark

- **Protocol ID:** `EXP-01`
- **Linked Hypotheses:** [`H1`, `H2`, `H4`](../hypotheses.md)
- **Target Repo Modules:** `datasets/`, `eeg/preprocessing/`, `models/baselines/`, `models/training/`, `models/evaluation/`, `experiments/results/`
- **Mode:** Reproducible offline + strictly causal sequential simulation (zero hardware required)

---

## 1. Objective

Systematically benchmark four decoder families—(1) Classical/Riemannian, (2) Compact Deep Learning, (3) EEG Foundation Models, and (4) Causal Alignment / Online Test-Time Adaptation (`OEA/ORA/AdaBN`)—across P300, SSVEP, and Motor Imagery datasets while:
1. Quantifying **non-causal preprocessing & batch-EA data leakage** vs. strictly causal online processing (`H1`).
2. Auditing **posterior probability calibration (ECE, Brier, NLL)** before and after calibration (`H2`).
3. Stress-testing **low-channel degradation (62 → 16 → 8 ch)** and **healthy-to-clinical ALS transfer** (`H4`).

---

## 2. Datasets & Montage Configurations

| Split / Role | Dataset | Paradigm | Subjects | Native Fs → Target Fs | Channels Tested |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Primary Multi-Paradigm** | `Lee2019_ERP` (OpenBMI) | P300 $6\times 6$ | 54 (2 sess) | 1000 → 250 Hz | Full 62 ch; 16 ch; **8 ch** (`Fz, Cz, Pz, Oz, P3, P4, PO7, PO8`) |
| **Primary Multi-Paradigm** | `Lee2019_MI` (OpenBMI) | 2-class MI | 54 (2 sess) | 1000 → 250 Hz | Full 62 ch; 20 ch sensorimotor; **8 ch** (`FC3, FC4, C3, Cz, C4, CP3, CP4, Pz`) |
| **Primary Multi-Paradigm** | `Lee2019_SSVEP` (OpenBMI) | 4-class SSVEP | 54 (2 sess) | 1000 → 250 Hz | Full 62 ch; **8 ch occipital** (`POz, PO3, PO4, PO7, PO8, O1, Oz, O2`) |
| **Clinical Transfer Target** | `BNCI2014_008` (Riccio, 2013) | ALS P300 $6\times 6$ | 8 ALS | 256 → 250 Hz | Native **8 ch** (`Fz, Cz, Pz, Oz, P3, P4, PO7, PO8`) |
| **Longitudinal Drift** | `BI2013a` | P300 ERP | 24 (up to 8 sess) | 512 → 250 Hz | Native 16 ch + 8 ch subset |
| **Literature Anchor (MI)** | `BNCI2014_001` (BCI IV 2a) | 4-class MI | 9 (2 sess) | 250 Hz | Native 22 ch |
| **High-ITR Anchor (SSVEP)** | Tsinghua Benchmark / BETA | 40-target SSVEP | 35 / 70 | 250 Hz | 9 ch occipital standard (`Pz, PO5, PO3, POz, PO4, PO6, O1, Oz, O2`) |

> **Clinical Transfer Protocol (`Lee2019_ERP` → `BNCI2014_008`):** Train exclusively on the 8-channel intersection of healthy OpenBMI subjects (resampled to 250 Hz with identical causal filtering); evaluate zero-shot + causal OTTA on all 8 ALS subjects in `BNCI2014_008` with zero ALS training labels.

---

## 3. Strictly Controlled Preprocessing Pipeline

Every model in a given comparison receives the **exact same preprocessed epochs** (Chevallier et al., 2024):

### Mode A — Strictly Causal Online Preprocessing (Primary)
- **Notch filter:** Causal 2nd-order IIR notch at 50 Hz (and 60 Hz for Korean OpenBMI data — verify mains line frequency per dataset!).
- **Bandpass filter:** Stateful causal 4th-order Butterworth (`scipy.signal.sosfilt` maintaining filter state `zi` continuously across the recording, never reset per epoch!):
  - P300 / ERP: `0.5–20 Hz` (epoch `[0.0, 0.8] s` post-stimulus, causal baseline `[-0.2, 0.0] s`).
  - Motor Imagery: `4–38 Hz` or `8–30 Hz` (epoch `[0.5, 3.5] s` post-cue).
  - SSVEP: `6–90 Hz` (or harmonic filter banks for FBCCA/FB-SSVEPformer; windows `0.5 s, 0.75 s, 1.0 s, 1.5 s`).
- **Downsampling:** Anti-aliased causal decimation to `250 Hz` (or `128 Hz` optional P300 ablation).
- **Artifact handling:** Causal amplitude/gradient rejection flag (mark contaminated trials with low reliability weight rather than silently dropping trials from online communication time!).

### Mode B — Offline Zero-Phase Reference (Leakage Audit Only)
- Identical cutoffs using zero-phase `filtfilt` + whole-session Batch Euclidean Alignment (`Batch EA`).
- **Reporting Rule:** Mode B is *only* used to measure the magnitude of non-causal inflation (`Δ = Mode B − Mode A`, testing `H1`).

---

## 4. Model Ladder & Adaptation Conditions

### Decoder Families
1. **Classical / Riemannian (`pyRiemann` / `scikit-learn`):**
   - P300: `xDAWN (4 comp) + ERPCovariances + TangentSpace + Shrinkage LDA / LogisticRegression`; `SWLDA`.
   - MI: `Covariances (OAS) + TangentSpace + LogisticRegression`; `FBCSP + Shrinkage LDA`.
   - SSVEP: `FBCCA` (training-free baseline); `eTRCA` / `TDCA` (within-subject calibrated upper-bound anchor).
2. **Compact Deep Learning (`Braindecode` / PyTorch):**
   - `EEGNet-8,2` (P300, MI, SSVEP).
   - `ShallowFBCSPNet` (MI).
   - `EEG-Conformer` (MI, P300).
   - `ATCNet` (MI).
   - `SSVEPformer` / `FB-SSVEPformer` (cross-subject zero-calibration SSVEP).
3. **EEG Foundation Models:**
   - `LaBraM-Base` (ICLR 2024) — evaluated in both *linear probe* and *parameter-efficient / full fine-tuning* modes.
   - `CBraMod` (ICLR 2025) — criss-cross spatio-temporal fine-tuning.
   - *(Optional secondary check: `EEGPT`, NeurIPS 2024.)*

### Alignment & Calibration Ablations (Applied Across Models)
- `C0`: **Within-Subject Calibrated Anchor** (Session 1 train → Session 2 test, upper-bound reference).
- `C1`: **Cross-Subject Zero-Calibration (Unaligned)** (LOSO / 5-fold subject-grouped CV).
- `C2`: **Cross-Subject + Oracle Batch EA** (non-causal leakage audit).
- `C3`: **Cross-Subject + Strictly Causal Recursive `OEA` / `ORA`** (initialized from source mean covariance $\bar{R}_{\text{src}}$ with shrinkage weight $\lambda_t = \frac{\kappa}{\kappa + t}$, updated causally at each trial $t$):
  $$\hat{R}_t = (1 - \gamma_t)\hat{R}_{t-1} + \gamma_t X_t X_t^\top, \qquad \tilde{X}_t = \hat{R}_t^{-1/2} X_t$$
- `C4`: **`C3` + Backprop-Free OTTA** (`AdaBN` running statistics + causal prototype drift check; optional comparison with entropy-minimization `TENT` to test collapse risk on imbalanced P300).
- `C5`: **`C4` + Uncertainty Calibration** (source-validation Temperature Scaling $\tau_0$ + causal online temperature/conformal quantile calibration).

---

## 5. Splitting, Leakage Prevention & Hyperparameter Discipline

- **Primary Evaluation Split:** Subject-independent **5-fold GroupKFold** (for `Lee2019` $N=54$, `BETA` $N=70$) or **Leave-One-Subject-Out (LOSO)** (for `BNCI2014_001` $N=9$, `BI2013a` $N=24$, Tsinghua $N=35$).
- **Nested Validation:** Within each training fold, hold out 15–20% of *source subjects* (never trials from target subjects!) for early stopping, hyperparameter selection, and initial temperature scaling $\tau_0$.
- **Reproducibility:** Fixed seeds (`42, 137, 2026`), deterministic PyTorch flags, logged Git commit hash, exact package versions (`mne`, `moabb`, `pyriemann`, `braindecode`, `torch`), and full per-subject CSV exports in `experiments/results/`.

---

## 6. Metrics & Statistical Analysis Plan

| Category | Metrics |
| :--- | :--- |
| **Discrimination** | P300: **ROC-AUC** (primary for imbalanced flashes), Balanced Accuracy, Character-level Accuracy @ $k=1\dots5$ sequences. MI/SSVEP: Balanced Accuracy, Macro-F1, Cohen's $\kappa$. |
| **Calibration & Uncertainty** | **Expected Calibration Error (ECE, 15 adaptive bins)**, **Brier Score**, **Negative Log-Likelihood (NLL)**, Reliability Diagrams. |
| **Adaptation Dynamics** | Warmup trajectory: cumulative accuracy & ECE across trials `1–10`, `11–30`, `31–60`, `61+`. |
| **Efficiency** | Parameter count, single-epoch inference time (ms, CPU & GPU), peak RAM/VRAM. |
| **Hypothesis Tests** | Per-subject paired two-sided **Wilcoxon signed-rank test**; multi-model **Friedman test + Holm–Bonferroni** post-hoc; effect size (**rank-biserial $r$**) + 95% stratified bootstrap CI (10,000 resamples). |
