# 04 — Real-Time LSL Systems, Dynamic Stopping & LLM-Assisted AAC

## 1. Bridging Offline Decoding to Closed-Loop Communication

The vast majority of EEG machine-learning papers stop at offline epoch accuracy. Turning a neural decoder into a real-time assistive communicator requires solving three coupled systems-and-decision-theory problems:
1. **Deterministic low-latency streaming** (from amplifier or dataset replay to decoded posterior).
2. **Optimal sequential stopping** (deciding *when* enough neural evidence has accumulated to emit a symbol).
3. **Trustworthy probabilistic fusion with language models** (combining noisy EEG likelihoods with contextual linguistic priors without overriding user agency).

---

## 2. Real-Time Streaming & Causal Simulation via Lab Streaming Layer (LSL)

### 2.1 Why MNE-LSL Is the Ideal Backbone for NeuroBridge
**Lab Streaming Layer (LSL)** is the de facto universal middleware for synchronized multi-modal biosignal research (supported natively by OpenBCI, BrainFlow, g.tec, BioSemi, BrainProducts, AntNeuro, and PsychoPy/Unity stimulus presenters).

**MNE-LSL** (the modern MNE-Python LSL library built over `liblsl`) solves NeuroBridge's Phase 2–5 "public datasets first, hardware later" requirement cleanly:
- **`PlayerLSL` / `PlayerRaw`:** Streams any MNE-compatible public dataset (loaded via MOABB) in real time at native sampling rate and chunk size (e.g., 10–20 ms chunks) with hardware-accurate timestamps and synchronized stimulus event markers.
- **`StreamLSL`:** Consumes live chunks into a thread-safe circular ring buffer with identical Python APIs whether the producer is a simulated dataset replay or a physical EEG amplifier.
- **Zero-rewrite hardware migration:** Swapping `PlayerRaw` (Phase 2–5) for a real OpenBCI/BrainFlow/clinical LSL outlet (Phase 6+) changes **zero lines** in `eeg/preprocessing`, `models/`, or `communicator/`.

### 2.2 End-to-End Real-Time Latency Budget
For interactive visual spellers (P300 SOA ~125–200 ms; SSVEP decision windows 0.5–1.5 s), end-to-end processing latency after epoch close should stay **$< 100\text{ ms}$** (ideally $< 50\text{ ms}$ for visual feedback smoothness):

| Pipeline Stage | Target Budget | Key Engineering Constraint |
| :--- | :---: | :--- |
| LSL packet chunking + transport | 10–20 ms | Chunk size 10–20 ms balances OS jitter vs. CPU polling overhead |
| Causal filtering + artifact check + OEA | 2–5 ms | Stateful IIR (`sosfilt` with `zi` state) + incremental covariance update |
| Decoder forward pass + calibration | 2–30 ms | `pyRiemann`/`EEGNet` <3 ms CPU; Foundation Models (LaBraM/CBraMod) require ONNX/FP16 GPU or quantized inference to stay <30 ms |
| BDS + LLM prior update + UI render | 5–30 ms | **Crucial:** Never block the stimulus-flash loop on synchronous remote LLM API calls! Compute next-character / next-word distributions asynchronously via local small LM (e.g., quantized 0.5B–3B model or cached character-level trie/beam) during the inter-symbol pause. |

---

## 3. Bayesian Dynamic Stopping (BDS)

### 3.1 Theoretical Formulation
In evoked-response spellers (P300, SSVEP, c-VEP), evidence arrives sequentially over repetitions or time slices $k = 1, \dots, K_{\max}$. Given a set of $M$ candidate symbols $\{c_1, \dots, c_M\}$ and sequential EEG observations $e_{1:k}$, Bayes' rule updates the posterior over symbols:

$$P(c_m \mid e_{1:k}, h) \propto P_{\text{LM}}(c_m \mid h) \prod_{j=1}^{k} p_{\text{EEG}}(e_j \mid c_m)$$

where $h$ is the typed text history.

**Ahmadi, Desain, & Thielen (2024)** formalized **Bayesian Dynamic Stopping (BDS)** via explicit **Bayesian risk minimization**: instead of stopping when $\max_m P(c_m \mid e_{1:k}) > \theta$ using an ad-hoc heuristic threshold $\theta$, BDS models target vs. non-target score distributions analytically and balances the expected cost of a **false positive / misclassification** against the time cost of **waiting for another repetition**.

### 3.2 The Hidden Assumption That Breaks Under Cross-Subject Zero-Calibration
Both standard Bayesian sequential updating and BDS critically rely on **calibrated likelihood ratios / class posteriors** $p_{\text{EEG}}(e_j \mid c_m)$:
- If an uncalibrated cross-subject CNN or foundation model is **overconfident** (e.g., outputs $p=0.95$ when true empirical accuracy is $0.68$), multiplying log-likelihood ratios across flashes causes the posterior to saturate after 1–2 sequences—triggering **catastrophic premature early stopping** and forcing a cascade of backspace corrections!
- Conversely, if the decoder is **underconfident** during OTTA adaptation, BDS waits until $K_{\max}$, eliminating all speed gains.

---

## 4. Language Model & LLM Fusion in BCI Communication

### 4.1 From n-Grams & Particle Filters to LLMs (2012 → 2026)
- **Speier et al. (2012, 2016)** pioneered Hidden Markov Model (HMM) and particle-filtering integration of character/word n-gram priors into P300 spellers, demonstrating 20–40%+ ITR/typing speed improvements without changing EEG hardware.
- **2024–2026 LLM-Assisted AAC:** Pre-trained causal LLMs (GPT-2, Llama/Qwen-class local models, BART/BERT re-rankers) bring long-range conversational context, multi-word sentence completion, typo recovery, and dynamic vocabulary pruning—dramatically reducing required keystrokes per sentence.

### 4.2 The Under-Studied Failure Mode: **LLM Dominance & User Agency Loss**
Combining powerful LLMs with noisy zero-calibration scalp EEG introduces a dangerous failure mode that most proof-of-concept papers overlook because they only test high-probability common English sentences:

> **The LLM-Dominance Paradox:**
> When the EEG decoder's likelihoods are noisy or miscalibrated and the LLM prior $P_{\text{LM}}(c_m \mid h)$ is sharp (low perplexity), Bayes fusion systematically **hallucinates the most probable English continuation** instead of what the user actually tried to spell—failing catastrophically on **proper nouns, medical/medication names, email addresses, passwords, multilingual code-switching, or non-standard phrasing**.

### 4.3 Principled Mitigation: Reliability-Weighted & Uncertainty-Gated Fusion
To preserve **user agency** while harvesting LLM speedups, NeuroBridge introduces a tempered, calibration-aware fusion rule:

$$\log P(c_m \mid e_{1:k}, h) = \alpha_t \log P_{\text{LM}}(c_m \mid h) + \frac{1}{\tau_t} \sum_{j=1}^{k} \log p_{\text{EEG}}(e_j \mid c_m) + \text{const}$$

where:
- $\tau_t$ is the **online temperature / calibration parameter** (estimated from source validation + online calibration / conformal risk control under OTTA), ensuring EEG log-likelihoods reflect true empirical discriminability.
- $\alpha_t \in [0, 1]$ is a **bounded prior weight** (optionally modulated by entropy/signal quality and capped so strong repeated EEG evidence *always* overrides the LLM prior within $K_{\max}$ repetitions!).
- **Mandatory Stress-Test Benchmark:** Evaluate LLM-assisted BCI communicators on **both**:
  1. **In-Distribution Conversational AAC Phrases** (e.g., daily caregiver communication & copy-spelling sentences), AND
  2. **High-Perplexity / Out-of-Vocabulary (OOV) Adversarial Strings** (e.g., uncommon proper names, alphanumeric codes, atypical words) to measure **User Intent Fidelity (Agency Preservation)** alongside typing speed!

---

## 5. Summary of Systems & Scientific Opportunities

Unifying **strictly causal LSL replay**, **zero-calibration online alignment/OTTA**, **calibrated uncertainty (temperature scaling / online conformal risk)**, **Bayesian Dynamic Stopping**, and **agency-preserving LLM prior fusion** closes the gap between offline EEG machine learning and real-world assistive communication—and produces an open, hardware-ready research platform that directly maps onto NeuroBridge's modular architecture.
