# Research Gap

> **Status:** Phase 1 Complete (v1.0 — grounded in 2012–2026 peer-reviewed BCI literature; see [`literature-review/`](literature-review/README.md)).

---

## Identified Gap (The Calibration-to-Communication Chasm)

Current non-invasive EEG-BCI research is fractured into two disconnected silos:

1. **Offline cross-subject & foundation-model decoding** (e.g., Euclidean/Riemannian Alignment, Online Test-Time Adaptation, EEGNet, EEG-Conformer, LaBraM, EEGPT, CBraMod) optimizes **offline, fixed-window classification accuracy**—frequently under non-causal filtering or batch test-set alignment leakage—while ignoring posterior probability calibration, sequential stopping, and live latency.
2. **High-speed BCI communication systems** (Bayesian Dynamic Stopping and Language-Model/LLM-assisted AAC spellers) assume **subject-calibrated, stationary, well-calibrated decoders**, causing catastrophic premature stopping or **LLM-dominance (user-agency loss)** when paired directly with noisy, overconfident zero-calibration cross-subject EEG models—especially on low-channel or clinical (ALS) recordings.

**NeuroBridge targets this exact gap:** designing, formally analyzing, and benchmarking a **strictly causal, uncertainty-calibrated, zero-calibration Brain-to-LLM communicator** that unifies recursive online alignment/OTTA, calibrated posterior/conformal risk estimation, Bayesian Dynamic Stopping (BDS), and agency-preserving LLM prior fusion inside a reproducible **real-time MNE-LSL simulation platform** across multiple paradigms (P300, SSVEP, MI) and both healthy (`OpenBMI`) and clinical ALS (`BNCI2014_008`) cohorts.

---

## Why It Matters

- **Clinical & Assistive Impact (ALS / Locked-In Users):** Caregivers and patients with severe motor/speech impairments (e.g., ALS) cannot tolerate 20–40 minutes of daily per-user EEG calibration or 64-channel gel caps, yet they equally cannot tolerate a "smart" LLM speller that hallucinates fluent text instead of spelling their exact medical needs or names. Solving calibration-free, uncertainty-calibrated communication on **8–16 channel** montages directly unlocks real-world daily AAC viability.
- **Scientific Rigor & Reproducibility:** While MOABB (Jayaram & Barachant, 2018; Chevallier et al., 2024) standardized *offline* BCI evaluation, the field lacks an open, strictly causal **end-to-end LSL replay benchmark** that exposes non-causal preprocessing leakage, evaluates Expected Calibration Error (ECE) alongside accuracy, and measures realistic communication **Utility (WPM / CPM with backspace cost)** under real-time latency constraints (`<100 ms`).
- **Solving BCI Inefficiency Across Paradigms:** Roughly 15–30% of users struggle with any single BCI paradigm (Lee et al., 2019). A modular decoder-to-communicator interface decouples neural front-ends (P300 / SSVEP / MI / Hybrid) from uncertainty calibration and language-guided stopping, allowing seamless paradigm adaptation without rebuilding the AAC stack.

---

## Evidence

Detailed literature analyses and verified references are maintained in [`research/literature-review/`](literature-review/README.md):

- **Paradigm trade-offs, BCI inefficiency & clinical ALS gap:** Lee et al. (2019, *GigaScience*, OpenBMI 54-subject tri-paradigm study); Riccio et al. (2013, *Front. Hum. Neurosci.*, ALS P300 `BNCI2014_008`); Dal Seno et al. (2010, *IEEE TNSRE*, Utility metric); Wolpaw et al. (2002). See [`01-bci-paradigms-and-communicators.md`](literature-review/01-bci-paradigms-and-communicators.md).
- **Decoders, Foundation Models & Alignment/OTTA:** Barachant et al. (2012, *IEEE TBME*); Lawhern et al. (2018, *JNE*, EEGNet); He & Wu (2020, *IEEE TBME*) & Wu et al. (2025, *JNE*, Revisiting EA); Song et al. (2023, *IEEE TNSRE*, EEG-Conformer); Altaheri et al. (2023, *IEEE TII*, ATCNet); Chen et al. (2023, *Neural Networks*, SSVEPformer); Jiang et al. (2024, *ICLR*, LaBraM); Wang et al. (2024, *NeurIPS*, EEGPT); Wang et al. (2025, *ICLR*, CBraMod). See [`02-sota-decoders-and-foundation-models.md`](literature-review/02-sota-decoders-and-foundation-models.md).
- **Benchmarking & Leakage Pitfalls:** Jayaram & Barachant (2018, *JNE*); Chevallier et al. (2024, MOABB reproducibility benchmark); Wang et al. (2017, Tsinghua SSVEP); Liu et al. (2020, BETA). See [`03-datasets-benchmarks-and-evaluation.md`](literature-review/03-datasets-benchmarks-and-evaluation.md).
- **Dynamic Stopping & Language-Model Fusion:** Speier et al. (2016, *JNE*, LM integration review); Ahmadi, Desain, & Thielen (2024, *Front. Hum. Neurosci.*, Bayesian Dynamic Stopping). See [`04-realtime-systems-and-llm-aac.md`](literature-review/04-realtime-systems-and-llm-aac.md).

---

## Existing Solutions & Limitations

| Existing Line of Work | Representative Studies | Primary Strength | Critical Limitation / Gap Left Open |
| :--- | :--- | :--- | :--- |
| **Classical Calibrated Spellers** | xDAWN + RG (Barachant, 2012); eTRCA (Nakanishi, 2018); TDCA (Liu, 2021) | High within-subject SNR & sub-ms CPU inference | Requires repetitive per-subject calibration; degrades across sessions/days without recalibration |
| **Zero-Calibration SSVEP & Cross-Subject DL** | FBCCA (Chen, 2015); EEGNet (Lawhern, 2018); SSVEPformer (Chen, 2023); ATCNet (Altaheri, 2023) | Removes or cuts per-subject training overhead | Evaluated primarily on offline fixed-window accuracy; poor probability calibration under subject shift |
| **EEG Foundation Models** | BIOT (2023); LaBraM (ICLR 2024); EEGPT (NeurIPS 2024); CBraMod (ICLR 2025) | Cross-dataset pre-training & flexible electrode layouts | Linear probes underperform specialists; heavy latency; unstudied in closed-loop BDS + LLM communication |
| **Alignment & Online TTA (EA/RA/OTTA)** | He & Wu (2020); Wu et al. (2025); 2024–2025 OTTA studies | Mitigates inter-subject covariance shift without labels | Many benchmarks leak future test trials via batch EA; online pseudo-labeling risks overconfident collapse on imbalanced P300 |
| **Bayesian Dynamic Stopping (BDS)** | Ahmadi, Desain, & Thielen (2024) | Principled risk-minimizing early stopping (higher ITR/SPM) | Assumes stationary, well-calibrated target/non-target likelihoods from calibrated decoders |
| **LM / LLM-Assisted BCI Spellers** | Speier et al. (2016); 2024–2026 LLM-AAC spellers | Large typing speed (WPM) & typo-recovery gains | Prone to **LLM dominance / hallucination** on rare/OOV strings when EEG posteriors are noisy or miscalibrated; lacks unified causal LSL benchmark |
| **Offline Benchmark Suites** | MOABB (Jayaram & Barachant, 2018; Chevallier et al., 2024) | Gold-standard offline cross-dataset reproducibility | Does not evaluate causal online streaming latency, sequential dynamic stopping, calibration (ECE), or end-to-end AAC Utility |

---

## Candidate Publishable Research Tracks

To focus thesis/paper execution without spreading thin across all paradigms simultaneously, NeuroBridge defines **one primary recommended track** and **two modular alternative/follow-up tracks**:

### Track A (Primary Recommended — Target: *IEEE TNSRE* / *Journal of Neural Engineering*)
**"Calibration-Free, Uncertainty-Calibrated Brain-to-LLM Communication Under Strictly Causal Streaming"**
- **Focus:** Pair strictly causal Online Alignment/OTTA (`OEA/ORA + AdaBN`) + online uncertainty calibration (temperature/conformal risk calibration) with Bayesian Dynamic Stopping and reliability-weighted LLM priors.
- **Datasets:** Primary P300 communication (`Lee2019_ERP` 54 subjects, `BNCI2014_008` 8 ALS patients, `BI2013a` 24 multi-session subjects) + cross-paradigm validation on SSVEP (Tsinghua Benchmark/BETA, `Lee2019_SSVEP`) and MI (`Lee2019_MI`, `BNCI2014_001`).
- **Signature Contributions:**
  1. Exposing & quantifying offline-to-online leakage (causal vs. non-causal filtering and causal OEA vs. batch EA).
  2. Proving that posterior calibration is the decisive bottleneck uniting zero-calibration cross-subject decoders with BDS and LLM priors.
  3. Introducing an **Agency Preservation Benchmark** (in-distribution AAC phrases vs. high-perplexity OOV strings) preventing LLM hallucination.
  4. Validating zero-shot healthy-to-ALS clinical transfer on 8-channel EEG (`BNCI2014_008`).

### Track B (Alternative / Paper 2 — Target: *IEEE TBME* / *JNE*)
**"Signal-Quality & Uncertainty-Guided Multi-Paradigm Adaptive Switching to Rescue BCI Inefficiency"**
- **Focus:** Exploit OpenBMI's 54-subject tri-paradigm recordings (`Lee2019_ERP`, `Lee2019_SSVEP`, `Lee2019_MI`) to dynamically route BCI-inefficient or visually fatigued users across paradigms (plus MI-gated active/idle rest states) under simulated low-channel (8 ch) and fatigue degradation.

### Track C (Alternative / Benchmark Paper — Target: *NeurIPS Datasets & Benchmarks* / *JNE*)
**"NeuroBridge-Stream: A Strictly Causal Real-Time LSL Benchmark Auditing Specialist Decoders vs. EEG Foundation Models"**
- **Focus:** Systematic accuracy, calibration (ECE), online latency (ms), memory, and low-channel robustness audit of `pyRiemann` + `EEGNet` + `EEG-Conformer` + `ATCNet` + `SSVEPformer` vs. `LaBraM` / `EEGPT` / `CBraMod` under live MNE-LSL replay.

> **Decision Gate:** Track A naturally subsumes the core infrastructure of Track C (causal LSL benchmark + specialist vs. FM comparison) and prepares the multi-paradigm foundation for Track B. All Phase 1 hypotheses ([`hypotheses.md`](hypotheses.md)) and protocols ([`experiment-protocols/`](experiment-protocols/)) are structured around **Track A** as the primary execution spine.
