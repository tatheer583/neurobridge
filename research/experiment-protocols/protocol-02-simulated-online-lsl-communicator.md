# Experiment Protocol 02 — Simulated Real-Time LSL Brain-to-LLM Communicator

- **Protocol ID:** `EXP-02`
- **Linked Hypotheses:** [`H2`, `H3`, `H4`](../hypotheses.md)
- **Target Repo Modules:** `eeg/acquisition/`, `paradigms/`, `models/`, `communicator/backend/`, `communicator/frontend/`, `experiments/results/`
- **Mode:** Live closed-loop real-time replay over **Lab Streaming Layer (`MNE-LSL`)**

---

## 1. Objective

Evaluate the full end-to-end **NeuroBridge Communicator** under realistic real-time streaming conditions—replacing static offline classification with live LSL packet streaming, causal epoching, online alignment/calibration, **Bayesian Dynamic Stopping (BDS)**, and **Reliability-Weighted LLM Prior Fusion**—and rigorously test the speed–accuracy–agency trade-off on both healthy and clinical ALS recordings.

---

## 2. Live LSL Replay Simulation Architecture

```
[Public Dataset Raw (MNE)]
        │  MNE-LSL PlayerRaw (real-time clock, 10–20 ms chunks, native Fs + marker stream)
        ▼
[LSL Network Bus] ──(EEG stream + Stimulus Marker stream)──► [eeg/acquisition: StreamLSL RingBuffer]
        │
        ▼
[eeg/preprocessing: Stateful Causal Filter + Artifact Gate + Recursive OEA/ORA]
        │
        ▼
[models: Zero-Calibration Decoder + Online Uncertainty Calibrator (τ_t)]
        │  (calibrated log-likelihoods + reliability score)
        ▼
[communicator/backend: Bayesian Dynamic Stopping (BDS) + Bounded LLM Prior Engine]
        │  (WebSocket JSON event: posterior distribution, stopping decision, latency metrics)
        ▼
[communicator/frontend: Real-Time Speller UI & Telemetry Logger]
```

> **Hardware-Parity Guarantee:** The `communicator/backend` and `eeg/` pipeline must have **zero awareness** that data originates from `PlayerRaw` rather than a physical amplifier. All timing metrics are measured using LSL synchronized wall-clock timestamps (`lsl.local_clock()`).

---

## 3. Experimental Conditions (2×3×2 Factorial Ablation)

### Factor 1 — Decoder Regime (Selected from `EXP-01` Winners)
1. **Calibrated Within-Subject Anchor** (upper bound: e.g., `xDAWN+RG` for P300, `eTRCA` for SSVEP).
2. **Zero-Calibration Compact Aligned** (`xDAWN+RG+ORA` / `EEGNet+OEA` / `SSVEPformer`).
3. **Zero-Calibration Fine-Tuned Foundation Model** (`LaBraM` or `CBraMod` + `OEA`).

### Factor 2 — Stopping & Calibration Policy (`H2`)
1. **Fixed-Length Baseline:** Fixed $K=5$ sequences (P300) or fixed $1.0\text{ s}$ window (SSVEP).
2. **Uncalibrated BDS:** Bayesian Dynamic Stopping (Ahmadi, Desain, & Thielen, 2024) fed raw softmax logits.
3. **Calibrated BDS (NeuroBridge):** BDS fed temperature-calibrated / conformal-risk-gated posteriors.

### Factor 3 — Language Model Fusion Policy (`H3`)
1. **EEG-Only (Uniform Prior):** $\alpha_t = 0$.
2. **Naive Unweighted LLM Fusion:** $\alpha_t = 1.0$, raw uncalibrated EEG logits + local causal LLM character prior.
3. **Reliability-Weighted Bounded LLM Fusion (NeuroBridge):**
   $$\log P(c_m \mid e_{1:k}, h) = \alpha_t \log P_{\text{LM}}(c_m \mid h) + \frac{1}{\tau_t} \sum_{j=1}^{k} \log p_{\text{EEG}}(e_j \mid c_m) + \text{const}$$
   where $\alpha_t \in [0, \alpha_{\max}]$ is bounded (e.g., $\alpha_{\max} \le 0.6$, decayed as repetition count $k$ grows so sustained neural evidence *always* overrides linguistic bias).

> **Local LLM Constraint:** Use an open-weights, locally hosted lightweight causal LM (e.g., quantized `Qwen2.5-1.5B` / `Llama-3.2-1B` / `GPT-2`) with incremental prefix KV-caching to compute exact next-character probability distributions over the speller alphabet `{A–Z, 0–9, SPACE, BACKSPACE}` in **$< 25\text{ ms}$** asynchronously during inter-symbol pauses.

---

## 4. Dual Text Evaluation Suites (Testing Speed AND User Agency)

To expose **LLM dominance / hallucination**, every subject's recorded EEG target/non-target flash pools (from `Lee2019_ERP`, `BNCI2014_008` ALS, `BI2013a`, and Tsinghua SSVEP) are evaluated via realistic **closed-loop character-stream replay** (sampling genuine subject-specific target vs. non-target EEG responses sequentially in chronological session order, preserving real session drift, and injecting realistic `BACKSPACE` recovery loops whenever an error is emitted!):

1. **Suite A — In-Distribution AAC Conversational Corpus (10 sentences / subject, ~300 chars):**
   - Everyday assistive communication phrases (e.g., *"PLEASE ADJUST MY PILLOW"*, *"I NEED WATER NOW"*, plus the native OpenBMI copy-spelling sentence *"NEURAL NETWORKS AND DEEP LEARNING"*).
   - Tests realistic **WPM / Utility speedup** from contextual LLM prediction.
2. **Suite B — High-Perplexity / Out-of-Vocabulary (OOV) Agency Stress Test (10 strings / subject, ~150 chars):**
   - Uncommon proper names, medications, and structured codes (e.g., *"DR ZYGMUNT"*, *"RILUZOLE 50MG"*, *"ROOM 4B9X"*).
   - Tests **User Agency Preservation**: a trustworthy BCI communicator must still let the user spell unexpected strings without the LLM silently rewriting them into high-probability English words!

---

## 5. Primary & Secondary Evaluation Metrics

| Metric | Definition / Formula | Why It Matters |
| :--- | :--- | :--- |
| **Dal Seno Utility ($U$, bits/min)** | Accounts for explicit `BACKSPACE` error-correction cycles (Dal Seno et al., 2010): drops to 0 if $P \le 0.5$. | Primary realistic communication throughput metric. |
| **Effective WPM / CPM** | Net correct characters per minute (after accounting for emitted errors + simulated backspace corrections + realistic $T_{\text{pause}} = 1.5\text{ s}$ inter-symbol gaze shift). | Directly interpretable clinical AAC metric. |
| **Wolpaw ITR (bits/min)** | Standard ITR including full selection + inter-symbol pause duration $T$. | Backward compatibility with prior BCI literature. |
| **Character Error Rate (CER) — In-Dist vs. OOV** | Levenshtein edit distance / reference length, reported separately for Suite A and Suite B. | Exposes LLM hallucination / dominance (`H3`). |
| **LLM Overcorrection Rate (%)** | Fraction of trials where the EEG-only argmax was **correct**, but LLM fusion flipped the final emission to an **incorrect** character. | Direct quantitative audit of user-agency violations. |
| **Backspace Ratio** | Total `BACKSPACE` selections / total net intended characters. | Measures user frustration & cognitive load. |
| **Mean Trial Duration / Repetitions ($\bar{K}$)** | Average flash sequences (P300) or window duration (SSVEP) per emitted symbol. | Quantifies fatigue reduction from BDS (`H2`). |
| **End-to-End LSL Latency (p50 / p95 / p99 ms)** | Wall-clock delta from final epoch sample timestamp (`lsl.local_clock()`) to backend decision emission. | Verifies hard real-time feasibility (`< 100 ms`, `H4`). |

---

## 6. Statistical Analysis & Failure-Mode Reporting

- **Stratified Analysis:** Report aggregate metrics across **all subjects** AND stratified by **High vs. Low SNR / BCI-Inefficient quartile** (bottom 25% of subjects on EEG-only accuracy) to verify whether NeuroBridge rescues poor performers without hurting strong performers.
- **Clinical Subgroup (`BNCI2014_008` ALS, $N=8$):** Report individual patient-level tables (S01–S08) alongside group median/IQR due to small clinical sample size.
- **Latency & Compute Profiling:** Record hardware spec (CPU model, GPU model, FP32 vs. ONNX/FP16) alongside p50/p95/p99 per-stage latency histograms (`LSL fetch`, `causal preprocess + OEA`, `decoder forward`, `BDS + LM step`).
- **Safety Gate for Future Live Human Trials:** Before transitioning from `PlayerRaw` simulation to live human subjects (Phase 6+), verify all electrical, IRB, photosensitive epilepsy (SSVEP flicker), and anonymization checklists in [`docs/safety.md`](../../docs/safety.md).
