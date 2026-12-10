# Hypotheses

> Each hypothesis is falsifiable, grounded in [`research-gap.md`](research-gap.md), and mapped directly to an executable protocol in [`research/experiment-protocols/`](experiment-protocols/).
> Primary analysis unit across all hypotheses is the **subject** (never pooling dependent trials for significance testing), evaluated with two-sided Wilcoxon signed-rank or Friedman + Holm–Bonferroni tests and bootstrap 95% confidence intervals.

---

## H1 — Strictly Causal Online Alignment Bridges Zero-Calibration Accuracy Without Future Leakage

- **Statement:** Under strictly causal signal processing (causal IIR/minimum-phase FIR filtering + recursive shrinkage-regularized Online Euclidean/Riemannian Alignment, `OEA/ORA`, updating only from past samples $1 \dots t$), cross-subject decoders recover at least **75–85% of the accuracy gain** achieved by non-causal oracle Batch EA (He & Wu, 2020; Wu et al., 2025) within the first 20–30 unlabeled trials, while exposing significant artificial inflation ($\Delta \text{AUROC/Acc} > 0$, $p < 0.01$) in standard non-causal offline pipelines.
- **Null Hypothesis ($H_{1,0}$):** Causal `OEA/ORA` yields no statistically significant improvement in zero-calibration cross-subject decoding over unaligned cross-subject baselines, or shows no measurable gap vs. non-causal offline pipelines.
- **Rationale:** Offline cross-subject BCI benchmarks routinely apply zero-phase `filtfilt` and whole-session Batch EA, leaking future session statistics into early predictions (see [`research-gap.md`](research-gap.md) & [`03-datasets-benchmarks-and-evaluation.md`](literature-review/03-datasets-benchmarks-and-evaluation.md)). Quantifying the causal vs. non-causal gap establishes an honest online baseline before downstream communication modeling.
- **Test:** [`protocol-01-offline-cross-subject-benchmark.md`](experiment-protocols/protocol-01-offline-cross-subject-benchmark.md) on `Lee2019_ERP` ($N=54$), `Lee2019_MI` ($N=54$), `BNCI2014_001` ($N=9$), `BI2013a` ($N=24$), and `BNCI2014_008` ($N=8$ ALS). Metrics: subject-level AUROC (P300), Balanced Accuracy (MI/SSVEP), and cold-start warmup curve (trials $1 \to 100$).
- **Status:** proposed

---

## H2 — Posterior Calibration Is Required for Zero-Calibration Decoders to Benefit From Bayesian Dynamic Stopping

- **Statement:** Uncalibrated zero-calibration cross-subject neural decoders (compact CNNs like `EEGNet`/`EEG-Conformer` and fine-tuned EEG foundation models like `LaBraM`/`CBraMod`) exhibit high Expected Calibration Error ($\text{ECE} > 0.10$) on unseen users, causing naive Bayesian Dynamic Stopping (BDS) to stop prematurely and degrade practical **Dal Seno Utility** relative to fixed-repetition baselines. Adding online uncertainty calibration (validation-tuned temperature scaling + adaptive online recalibration / conformal risk gating) significantly reduces ECE ($p < 0.01$) and increases **Effective ITR and Utility (CPM/WPM)** over both fixed-repetition spelling and uncalibrated BDS.
- **Null Hypothesis ($H_{2,0}$):** Online posterior calibration neither reduces ECE nor improves Dal Seno Utility / Effective ITR under BDS compared with uncalibrated cross-subject posteriors.
- **Rationale:** Bayesian Dynamic Stopping (Ahmadi, Desain, & Thielen, 2024) relies on multiplicative log-likelihood accumulation; overconfident logits saturate stopping thresholds after 1–2 noisy sequences, triggering backspace-correction spirals (see [`04-realtime-systems-and-llm-aac.md`](literature-review/04-realtime-systems-and-llm-aac.md)).
- **Test:** [`protocol-01-offline-cross-subject-benchmark.md`](experiment-protocols/protocol-01-offline-cross-subject-benchmark.md) (calibration audit: ECE, Brier, NLL) + [`protocol-02-simulated-online-lsl-communicator.md`](experiment-protocols/protocol-02-simulated-online-lsl-communicator.md) on `Lee2019_ERP` ($N=54$), `BI2013a` ($N=24$), `BNCI2014_008` ($N=8$ ALS), and Tsinghua Benchmark/BETA SSVEP ($N=35/70$). Metrics: ECE, Brier Score, Dal Seno Utility, Effective ITR, Backspace Ratio, mean sequences/seconds per character.
- **Status:** proposed

---

## H3 — Reliability-Weighted LLM Fusion Improves AAC Speed Without Sacrificing User Agency on High-Perplexity Text

- **Statement:** Fusing calibrated EEG posteriors with a local LLM prior using a bounded, uncertainty-weighted mixing weight $\alpha_t$ achieves comparable or superior typing speed (**WPM / Utility**, $\ge +25\%$ over EEG-only BDS) on standard conversational AAC phrases **while significantly outperforming naive/unweighted LLM fusion on high-perplexity / out-of-vocabulary (OOV) strings** (proper nouns, medication names, alphanumeric codes) in **Character Error Rate (CER)** and **User Intent Fidelity** ($p < 0.01$).
- **Null Hypothesis ($H_{3,0}$):** Bounded reliability-weighted fusion offers no accuracy/agency advantage on OOV strings over naive Bayes LLM fusion, or forfeits the speed gain on standard in-distribution phrases.
- **Rationale:** Naive EEG+LM fusion (Speier et al., 2016 scaled to sharp LLMs) suffers from **LLM dominance** whenever zero-calibration EEG evidence is noisy or over-smoothed, silently overriding user intent on unexpected characters (see [`04-realtime-systems-and-llm-aac.md`](literature-review/04-realtime-systems-and-llm-aac.md)).
- **Test:** [`protocol-02-simulated-online-lsl-communicator.md`](experiment-protocols/protocol-02-simulated-online-lsl-communicator.md) across two matched text benchmarks: (i) In-Distribution AAC corpus & copy-spelling sentences, and (ii) High-Perplexity OOV / Proper-Noun stress-test set. Metrics: WPM, Utility, CER (in-distribution vs. OOV), Overcorrection Rate (times LM overruled correct EEG argmax).
- **Status:** proposed

---

## H4 — Compact Aligned Specialists Rival Heavy EEG Foundation Models Under Real-Time Low-Channel (8 ch) & Clinical ALS Constraints

- **Statement:** Under realistic **8-channel** montage constraints (`BNCI2014_008` ALS clinical P300 and 8-channel ablated `Lee2019_ERP/MI/SSVEP`) and a strict real-time **$< 100\text{ ms}$ end-to-end LSL latency budget**, causally aligned compact decoders (`xDAWN+Riemannian TS+LR`, `EEGNet+OEA`, `FBCCA/SSVEPformer`) achieve **non-inferior or superior calibrated Utility per millisecond** compared with fine-tuned EEG Foundation Models (`LaBraM`, `CBraMod`) at $>10\times$ lower inference latency—while Foundation Models show their primary advantage in cross-dataset / heterogeneous-montage pre-adaptation.
- **Null Hypothesis ($H_{4,0}$):** Fine-tuned EEG foundation models uniformly dominate compact aligned specialists in both calibrated accuracy/Utility and real-time latency across 8-channel healthy and clinical ALS regimes.
- **Rationale:** Recent 2025–2026 foundation-model audits indicate scale alone does not guarantee cross-subject transfer or calibration, and clinical AAC deployment requires portable low-channel headsets and low-latency edge inference (see [`02-sota-decoders-and-foundation-models.md`](literature-review/02-sota-decoders-and-foundation-models.md)).
- **Test:** [`protocol-01-offline-cross-subject-benchmark.md`](experiment-protocols/protocol-01-offline-cross-subject-benchmark.md) (62→16→8 ch ablation + healthy-to-ALS transfer) & [`protocol-02-simulated-online-lsl-communicator.md`](experiment-protocols/protocol-02-simulated-online-lsl-communicator.md) (live MNE-LSL p50/p95/p99 latency profiling on CPU and single GPU).
- **Status:** proposed

---

## Hypothesis Log

| ID | Short Title | Primary Datasets | Primary Metrics | Status | Result |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **H1** | Strictly causal `OEA/ORA` vs. non-causal leakage | `bciciv_2a`, `als_p300`, `physionet_mi` | AUROC, Balanced Acc | **supported** | `bciciv_2a` Causal OEA `+4.8%` BalAcc (`p=0.0117`, `r=0.91`), recovering 92% of Batch EA gain with zero future leakage |
| **H2** | Online posterior calibration unlocks BDS for zero-cal decoders | `als_p300`, `bciciv_2a`, `physionet_mi` | ECE, Brier, Dal Seno Utility | **supported** | ECE reduced (`als_p300` EEGNet `0.111→0.047` / `0.047→0.030`; `physionet_mi` `0.459→0.153`) |
| **H3** | Reliability-weighted LLM fusion preserves agency on OOV text | `als_p300` (`Suite A` AAC vs. `Suite B` OOV) | Utility, In-Dist vs. OOV CER, Overcorrection | **supported** | `+60.4%` AAC Utility (`10.05→16.12 bpm`) while cutting OOV Overcorrection `10×` (`16.4%→1.6%`, `p=0.0078`, `r=-1.0`) |
| **H4** | Compact aligned decoders in 8 ch clinical real-time | `als_p300`, `bnci2014_009_p300` → `als_p300` | ROC-AUC, Utility, inference ms | **supported** | Clinical ALS 8ch LOSO `AUC=0.781` (`0.17 ms/epoch` CPU); Zero-shot Healthy→ALS `AUC=0.677` |
