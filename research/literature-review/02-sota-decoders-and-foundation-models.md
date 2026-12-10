# 02 — SOTA Decoders, Transfer Learning & EEG Foundation Models

## 1. Taxonomy of EEG Decoding Families

Modern EEG-BCI decoding spans four distinct architectural eras. A rigorous publication-grade benchmark in NeuroBridge must include strong baselines from **all four families**, because large-scale reproducibility studies (Chevallier et al., 2024) prove that well-regularized classical/Riemannian methods still rival or outperform unadapted deep models on small-to-medium BCI datasets.

---

## 2. Classical & Riemannian Geometry Decoders (Strong Indispensable Baselines)

### 2.1 Riemannian Geometry (`pyRiemann`)
Introduced to BCI by **Barachant et al. (2012)**, Riemannian methods represent each EEG trial $X \in \mathbb{R}^{C \times T}$ via its spatial covariance matrix (or xDAWN-augmented ERP super-trial covariance for P300) on the manifold of Symmetric Positive Definite (SPD) matrices $\mathcal{P}(C)$:
- **MDM (Minimum Distance to Riemannian Mean):** Classifies trials by affine-invariant Riemannian geodesic distance to class Fréchet means. Extremely sample-efficient and robust to noise.
- **Tangent Space Projection + Regularized Linear Classifier (`TS + LR / SVM / Shrinkage LDA`):** Projects SPD matrices onto the Euclidean tangent space at the geometric mean, enabling standard regularized linear classifiers.
- **Empirical Standing:** In the largest open BCI benchmark to date (**MOABB**, Chevallier et al., 2024), Riemannian Tangent Space pipelines (`xDAWN + Cov + TS + LR` for P300; `Cov + TS + LR` for MI) consistently rank at or near the top across dozens of datasets—especially in low-data regimes—with millisecond-level CPU inference.

### 2.2 SSVEP Spatial-Spectral Decoders
- **FBCCA (Chen et al., 2015):** Filter Bank Canonical Correlation Analysis decomposes EEG into harmonic sub-bands and computes canonical correlations against sinusoidal reference templates. **Strictly training-free (zero-calibration)**, making it the gold-standard calibration-free SSVEP baseline.
- **TRCA / eTRCA (Nakanishi et al., 2018):** Task-Related Component Analysis maximizes inter-trial covariance reproducibility to extract subject-specific spatial filters. Ensemble TRCA (`eTRCA`) concatenates filters across all target frequencies, dramatically boosting short-window (<1 s) accuracy—at the cost of requiring multi-trial subject calibration for every target.
- **TDCA (Liu et al., 2021):** Task-Discriminant Component Analysis extends spatial-temporal filtering via linear discriminant criteria on time-delayed augmented signals, surpassing `eTRCA` in individually calibrated short-window SSVEP spelling.

---

## 3. Compact Task-Specific Deep Learning Decoders

| Model | Citation | Core Mechanism | Primary Strength | Known Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **EEGNet** | Lawhern et al. (2018) | Temporal conv → depthwise spatial conv → separable conv (~2–3K params) | Universal lightweight cross-paradigm baseline (P300, MI, ERN); tiny latency | Capacity ceiling on large multi-subject pools; sensitive to subject shift |
| **ShallowConvNet / DeepConvNet** | Schirrmeister et al. (2017) | Band-power-inspired temporal-spatial squaring/log-pooling CNN | Strong MI spectral feature extraction (`Braindecode` standard) | Overfits small single-subject sets; poorer calibration out-of-distribution |
| **EEG-Conformer** | Song et al. (2023) | Local 1D temporal+spatial CNN stem + multi-head self-attention | Captures both local oscillatory bursts and global temporal context | Higher variance across subjects without careful regularization/alignment |
| **ATCNet** | Altaheri et al. (2023) | Sliding-window conv stem + multi-head attention + Temporal Conv Net (TCN) | SOTA compact MI accuracy on `BNCI2014_001` (BCI Comp IV 2a) | Specialized primarily for MI; sensitive to hyperparameter/window tuning |
| **SSVEPformer / FB-SSVEPformer** | Chen et al. (2023) | Complex FFT frequency spectrum input + CNN/MLP + Transformer encoder | Strong **zero-calibration cross-subject** SSVEP transfer learning | Requires fixed frequency/window spectral alignment |

---

## 4. EEG Foundation Models (2024–2026 Frontier)

Self-supervised pre-training on thousands of hours of heterogeneous scalp EEG has produced a new class of general-purpose EEG backbones:

1. **BIOT (Yang et al., NeurIPS 2023):** Channel-independent tokenization designed to cope with mismatched channel montages, missing channels, and varying sampling rates across clinical and BCI datasets.
2. **LaBraM (Jiang, Zhao, & Lu, ICLR 2024 Spotlight):** Trains a vector-quantized neural spectrum tokenizer + patch Transformer on ~2,500 hours of EEG across ~20 datasets. Strong cross-dataset transfer across ERP, MI, emotion, and clinical anomaly tasks.
3. **EEGPT (Wang et al., NeurIPS 2024):** Pre-trained universal Transformer utilizing spatio-temporal alignment and dual self-supervised losses (masked reconstruction + representation alignment), scaling flexibly across electrode layouts.
4. **CBraMod (Wang et al., ICLR 2025):** Introduces a **criss-cross Transformer** with parallel spatial and temporal attention blocks and asymmetric conditional positional encodings to explicitly model EEG's heterogeneous spatial-temporal structure across arbitrary montages.

### Critical Reality Check from 2025–2026 Benchmarks
Recent unified cross-subject evaluations (`EEG-FM-Bench`, `NeurIPS EEG-Bench`, `NeuroAdapt-Bench`) surface three sobering findings directly relevant to NeuroBridge:
- **Linear probing underperforms:** Frozen foundation-model embeddings often lose to well-tuned Riemannian or compact CNN baselines; competitive transfer usually requires full or parameter-efficient fine-tuning (LoRA / adapter layers).
- **Scale ≠ automatic cross-subject immunity:** Inter-subject distribution shift (skull conductivity, electrode placement jitter, individual alpha frequency, ERP latency shift) still causes severe zero-shot accuracy drops and **miscalibrated softmax confidence**.
- **Inference latency & compute trade-off:** Multi-million-parameter Transformers introduce non-trivial compute and memory footprints compared with sub-millisecond `pyRiemann` or `EEGNet` inference, which must be measured explicitly under real-time LSL streaming budgets.

---

## 5. Cross-Subject Transfer Learning, Alignment & Online Test-Time Adaptation (OTTA)

### 5.1 Euclidean Alignment (EA) & Riemannian Alignment (RA)
Pioneered by **He & Wu (2020)** and thoroughly revisited by **Wu et al. (2025)**, **Euclidean Alignment** whitens each subject's trials using the inverse square root of the subject's mean spatial covariance matrix:

$$\bar{R} = \frac{1}{N}\sum_{i=1}^{N} X_i X_i^\top, \qquad \tilde{X}_i = \bar{R}^{-1/2} X_i$$

so that every subject's mean covariance equals the identity matrix $I_C$. **Riemannian Alignment (RA)** performs the analogous parallel transport / recentering using the Riemannian Fréchet mean on the SPD manifold.

> **Critical Methodological Warning (Causal vs. Non-Causal Leakage):**
> Computing $\bar{R}$ across *all* unlabeled trials of a target test subject offline (`batch EA`) leaks future trials into early predictions and is physically impossible in a real-time BCI! In an honest online communicator, NeuroBridge must enforce **strictly causal Online Euclidean/Riemannian Alignment (OEA/ORA)**—updating $\bar{R}_t$ recursively using only trials $1 \dots t$ (or exponentially weighted moving covariance with shrinkage regularization during cold start $t < C$).

### 5.2 Online Test-Time Adaptation (OTTA)
Recent 2024–2026 BCI OTTA methods combine recursive alignment (`OEA/ORA`) with lightweight unlabeled online updates:
- **Adaptive Batch Normalization (AdaBN / Test-Time BN statistics update):** Zero-gradient, low-latency, immune to catastrophic forgetting.
- **Entropy Minimization / Confidence-Filtered Pseudo-Labeling (e.g., TENT / CoTTA variants):** Risky under noisy single-trial EEG—false confident updates can trigger **confirmation-bias collapse**, especially on imbalanced P300 target/non-target ratios (1:5 or 1:11)!
- **Backpropagation-free prototype / mean-covariance updating:** Emerging as the safest, fastest class of OTTA for live streaming BCIs.

---

## 6. Uncertainty Quantification & Posterior Calibration (The Missing Layer)

Deep neural networks—and especially zero-shot cross-subject EEG classifiers undergoing OTTA—are notoriously **overconfident under distribution shift**. Standard metrics to audit reliability (rarely reported in BCI papers!) include:
- **Expected Calibration Error (ECE)** and **Brier Score**
- **Negative Log-Likelihood (NLL)**
- **Conformal Prediction Coverage & Prediction Set Size** (online / adaptive conformal inference under non-stationarity)

When a BCI decoder feeds into a **downstream decision system**—specifically **Bayesian Dynamic Stopping (BDS)** or **LLM prior fusion**—poorly calibrated posteriors directly degrade end-to-end communication speed and accuracy. Post-hoc or online **Temperature Scaling**, **Dirichlet/Bayesian calibration**, or **Conformal Risk Control** forms the theoretical bridge between modern deep/foundation EEG decoders and trustworthy real-time BCI communicators.
