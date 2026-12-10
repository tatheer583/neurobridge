# 03 — Public Datasets, Benchmarks & Evaluation Hygiene

## 1. Strategic Dataset Selection for NeuroBridge

Because NeuroBridge executes Phases 1–5 using **public EEG datasets + real-time LSL replay** (before human hardware collection), dataset selection must satisfy four publication criteria:
1. **Cross-paradigm continuity** (testing P300, SSVEP, and MI on the same cohort to evaluate paradigm generalizability and BCI inefficiency).
2. **Clinical ecological validity** (including actual disabled/ALS end-users with low channel count, not solely healthy university cohorts).
3. **Multi-session longitudinal shift** (measuring cross-day non-stationarity, not just single-session IID splits).
4. **Open reproducibility via MOABB / standard loaders** so reviewers can verify every number.

---

## 2. Curated Core Dataset Suite

| Dataset (`MOABB` / Source) | Paradigm | Subjects | Sessions | Channels | Sampling Rate | Key Characteristics & Role in NeuroBridge |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Lee2019_ERP`** (OpenBMI; Lee et al., 2019) | P300 Face Speller ($6\times 6$, 36 symbols) | **54** healthy | 2 | 62 EEG (+4 EMG) | 1,000 Hz | **Primary P300 speller benchmark**: 33-char copy-spelling (*"NEURAL NETWORKS AND DEEP LEARNING"*), up to 5 sequences (60 flashes/char). Supports dense→sparse channel ablation (62→16→8 ch). |
| **`Lee2019_SSVEP`** (OpenBMI; Lee et al., 2019) | SSVEP (4 targets: 5.45, 6.67, 8.57, 12.0 Hz) | **54** healthy | 2 | 62 EEG (+4 EMG) | 1,000 Hz | **Same 54 subjects as `Lee2019_ERP` & `Lee2019_MI`** — enables exact cross-paradigm BCI inefficiency & adaptive switching analysis. |
| **`Lee2019_MI`** (OpenBMI; Lee et al., 2019) | Motor Imagery (2-class: Left vs. Right hand) | **54** healthy | 2 | 62 EEG (+4 EMG) | 1,000 Hz | High BCI-inefficiency stress test + cross-session transfer + asynchronous active/rest switch benchmark. |
| **`BNCI2014_008`** (Riccio et al., 2013) | Clinical P300 Speller ($6\times 6$) | **8 ALS patients** | 1 | **8 EEG** | 256 Hz | **Clinical & low-channel validity anchor**: real ALS target population; exposes whether healthy-trained cross-subject decoders + LLM/BDS transfer to clinical EEG. |
| **`BI2013a`** (Brain Invaders; Vaineau et al., 2019) | P300 Adaptive ERP (non-matrix / game) | **24** healthy | Up to 8 | 16 EEG | 512 Hz | **Longitudinal multi-session drift** benchmark (8 sessions/subject) for evaluating causal OTTA stability over time. |
| **`BNCI2014_001`** (BCI Comp IV 2a) | Motor Imagery (4-class: L/R/Feet/Tongue) | 9 healthy | 2 | 22 EEG (+3 EOG) | 250 Hz | Universal literature anchor for comparing MI decoders (`EEGNet`, `ATCNet`, `EEG-Conformer`, `LaBraM`, `CBraMod`, `TS+LR`) against published numbers. |
| **Tsinghua Benchmark** (Wang et al., 2017) | High-speed SSVEP Speller (40-target JFPM, 8.0–15.8 Hz) | 35 healthy | 1 (6 blocks) | 64 EEG | 250 Hz | High-ITR 40-character SSVEP spelling benchmark (`FBCCA`, `eTRCA`, `TDCA`, `SSVEPformer`, BDS+LLM). |
| **Tsinghua BETA** (Liu et al., 2020) | Real-world QWERTY SSVEP Speller (40-target) | **70** healthy | 1 (4 blocks) | 64 EEG | 250 Hz | Non-shielded, noisier realistic SSVEP spelling benchmark for stress-testing zero-calibration SSVEP + LLM fusion. |

> **Why OpenBMI (`Lee2019`) + `BNCI2014_008` (ALS) is a publication powerhouse:**
> Testing cross-subject transfer from 54 healthy OpenBMI subjects onto unseen OpenBMI subjects **and** onto 8 clinical ALS patients (using the shared 8-channel 10–20 intersection) directly answers reviewers' #1 clinical question: *"Does your zero-calibration BCI communicator actually help real assistive-communication users with low-channel headsets?"*

---

## 3. MOABB Reproducibility Lessons (Chevallier et al., 2024)

The largest EEG-BCI reproducibility study (**Chevallier et al., 2024**) evaluated dozens of classical, Riemannian, and deep pipelines across >30 MOABB datasets and established key lessons NeuroBridge enforces from Day 1:
1. **Single-dataset claims do not generalize:** Improvements on `BNCI2014_001` (only 9 subjects) frequently fail statistical significance across multi-dataset cohorts.
2. **Preprocessing dominates architecture variance:** Filter cutoff, causal vs. zero-phase filtering, resampling, epoch windowing, and baseline correction must be held **strictly identical** across all compared decoders.
3. **Hyperparameter tuning asymmetry invalidates comparisons:** Deep models tuned on target test subjects while classical baselines stay at defaults produce misleading wins. All hyperparameter selection must occur strictly inside **nested source-subject validation folds**.

---

## 4. Methodological Hygiene & Data-Leakage Audit Checklist

Top venues (IEEE TNSRE, JNE, NeurIPS, ICLR) routinely reject BCI papers for subtle leakage. NeuroBridge forbids all five of the following traps:

| Leakage / Validity Trap | Why It Corrupts Results | NeuroBridge Mandatory Safeguard |
| :--- | :--- | :--- |
| **1. Non-causal (`filtfilt`) filtering in "online" claims** | Zero-phase IIR/FIR filtering uses future samples after time $t$, inflating short-window ERP/SSVEP accuracy and hiding group delay. | Strictly separate **Offline Reference Mode** (`filtfilt`, clearly labeled) from **Causal Online Mode** (minimum-phase FIR / causal Butterworth IIR with logged group delay). |
| **2. Batch Test-Set Alignment (`Offline EA/RA`)** | Computing $\bar{R}^{-1/2}$ over the entire test subject's session leaks future trials into Trial 1 and assumes infinite buffer latency. | Report **Batch EA** strictly as an *oracle upper bound*; primary method uses **Strictly Causal Recursive OEA/ORA** updating only from past samples $1 \dots t$ (initialized with source mean covariance + shrinkage). |
| **3. Random trial-level train/test splits** | Adjacent EEG trials share strong temporal autocorrelation (drift, muscle state, alpha phase), causing massive accuracy inflation. | Enforce **Chronological Within-Session**, **Cross-Session** (train Session 1 → test Session 2), and **Leave-One-Subject-Out (LOSO)** / **Leave-Group-Out** splits. |
| **4. Channel/Scaler fitting across train+test** | Fitting z-score scalers, ICA unmixing matrices, or CSP spatial filters on pooled data leaks target distribution. | Fit every preprocessing transform strictly inside the training fold (`scikit-learn` `Pipeline` discipline); online artifact rejection uses causal thresholds / ASR trained only on source or initial resting baseline. |
| **5. Unfair ITR & cherry-picked subjects** | Omitting gaze-shift / inter-symbol pause time inflates ITR; dropping "BCI-illiterate" subjects hides system failure. | Always include **all subjects** (stratifying poor vs. good performers explicitly), include realistic inter-symbol time $T_{\text{pause}}$, and report **Dal Seno Utility** alongside Wolpaw ITR. |

---

## 5. Statistical Validation Protocol

To meet IEEE TNSRE / JNE statistical rigor:
- **Subject-level unit of analysis:** Never treat dependent epochs from the same subject as independent samples for $p$-values; aggregate primary metrics per subject ($N=54$ for OpenBMI, $N=24$ for BI2013a, $N=35/70$ for Tsinghua, $N=8$ for ALS).
- **Non-parametric hypothesis testing:** Use two-sided **Wilcoxon signed-rank tests** for pairwise model comparisons, and **Friedman test + Holm–Bonferroni / Nemenyi post-hoc correction** for multi-model ladders.
- **Effect sizes & confidence intervals:** Report **matched-pairs rank-biserial correlation ($r$)** or **Cohen's $d_z$** alongside 95% bootstrap confidence intervals across subjects—not $p$-values alone.
- **Calibration statistics:** Report **ECE** (15-bin adaptive binning), **Brier Score**, **NLL**, and **reliability diagrams** before and after uncertainty calibration.
