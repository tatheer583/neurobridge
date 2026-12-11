# NeuroBridge Literature Review

This directory contains the Phase 1 deep literature synthesis grounding NeuroBridge's research gap, hypotheses, and experimental protocols. All claims and references are anchored in peer-reviewed BCI, neural engineering, and machine-learning literature (spanning foundational benchmarks through 2024–2026 state of the art).

## Reading Order

1. **[01 — BCI Paradigms & Communicators](01-bci-paradigms-and-communicators.md)**
   Comparative analysis of P300, SSVEP, Motor Imagery (MI), c-VEP, and Hybrid paradigms across Information Transfer Rate (ITR), practical typing Utility, calibration overhead, BCI inefficiency (15–30%), visual/cognitive fatigue, and clinical translation (ALS / locked-in syndrome).
2. **[02 — SOTA Decoders, Transfer Learning & Foundation Models](02-sota-decoders-and-foundation-models.md)**
   Progression from classical spatial filters and Riemannian geometry (`xDAWN`, `CSP`, `MDM`, `TS+LR`, `FBCCA`, `TRCA/eTRCA`, `TDCA`) to compact deep models (`EEGNet`, `EEG-Conformer`, `ATCNet`, `SSVEPformer`), EEG foundation models (`BIOT`, `LaBraM`, `EEGPT`, `CBraMod`), Euclidean/Riemannian Alignment, Online Test-Time Adaptation (OTTA), and uncertainty calibration / conformal prediction.
3. **[03 — Public Datasets, Benchmarks & Evaluation Hygiene](03-datasets-benchmarks-and-evaluation.md)**
   Technical audit of core public datasets (`OpenBMI / Lee2019`, `BNCI2014_008` ALS P300, `BI2013a`, `BNCI2014_009`, `BNCI2014_001`, Tsinghua Benchmark & `BETA`), MOABB reproducibility lessons, common data-leakage traps (non-causal filtering, batch test-set alignment), and statistical validation standards.
4. **[04 — Real-Time LSL Systems, Dynamic Stopping & LLM-Assisted AAC](04-realtime-systems-and-llm-aac.md)**
   Closed-loop MNE-LSL / `pylsl` streaming simulation, causal processing latency budgets, Bayesian Dynamic Stopping (BDS), probabilistic language model / LLM fusion, and the critical **posterior miscalibration & LLM-dominance failure mode** under zero-calibration EEG decoding.
5. **[05 — Worldwide BCI Landscape, Industry Benchmarks, Governance & Global Positioning](05-global-bci-landscape-and-positioning.md)**
   Global map of leading academic labs (North America, Europe, Asia-Pacific), invasive vs. non-invasive commercial leaders (Cognixion AXON-R, Synchron + Apple BCI HID, Neuralink, Tsinghua NEO), open-source platform comparison (BCI2000, OpenViBE, Timeflux, MEDUSA, MOABB), 2025–2026 global regulation & UNESCO neurorights alignment, global AAC equity gap, and international journal/award/grant targets.

## Synthesis Connections

- Identified gap and thesis tracks: [`../research-gap.md`](../research-gap.md)
- Falsifiable hypotheses and statistical plan: [`../hypotheses.md`](../hypotheses.md)
- Experimental protocols:
  - [`../experiment-protocols/protocol-01-offline-cross-subject-benchmark.md`](../experiment-protocols/protocol-01-offline-cross-subject-benchmark.md)
  - [`../experiment-protocols/protocol-02-simulated-online-lsl-communicator.md`](../experiment-protocols/protocol-02-simulated-online-lsl-communicator.md)

---

## Core Reference Bibliography

### BCI Foundations, Paradigms & Evaluation Metrics
1. **Wolpaw, J. R., Birbaumer, N., McFarland, D. J., Pfurtscheller, G., & Vaughan, T. M. (2002).** Brain–computer interfaces for communication and control. *Clinical Neurophysiology*, 113(6), 767–791.
2. **Dal Seno, B., Matteucci, M., & Mainardi, L. T. (2010).** The Utility Metric: A Novel Method to Assess the Overall Performance of Discrete Brain–Computer Interfaces. *IEEE Transactions on Neural Systems and Rehabilitation Engineering (TNSRE)*, 18(1), 20–28.
3. **Riccio, A., Simione, L., Schettini, F., Pizzimenti, A., Inghilleri, M., Belardinelli, M. O., Mattia, D., & Cincotti, F. (2013).** Attention and P300-based BCI performance in people with amyotrophic lateral sclerosis. *Frontiers in Human Neuroscience*, 7, 732. (Dataset: `BNCI2014_008`)
4. **Lee, M.-H., Kwon, O.-Y., Kim, Y.-J., Kim, H.-K., Lee, Y.-E., Williamson, J., Fazli, S., & Lee, S.-W. (2019).** EEG dataset and OpenBMI toolbox for three BCI paradigms: an investigation into BCI illiteracy. *GigaScience*, 8(5), giz002. (Datasets: `Lee2019_MI`, `Lee2019_ERP`, `Lee2019_SSVEP`)
5. **Wang, Y., Chen, X., Gao, X., & Gao, S. (2017).** A Benchmark Dataset for SSVEP-Based Brain–Computer Interfaces. *IEEE TNSRE*, 25(10), 1746–1752.
6. **Liu, B., Huang, X., Wang, Y., Chen, X., & Gao, X. (2020).** BETA: A Large Benchmark Database Toward SSVEP-BCI Application. *Frontiers in Neuroscience*, 14, 627.

### Reproducibility & Open Benchmarks
7. **Jayaram, V., & Barachant, A. (2018).** MOABB: Trustworthy algorithm benchmarking for BCIs. *Journal of Neural Engineering*, 15(6), 066011.
8. **Chevallier, S., Carrara, I., Aristimunha, B., Guetschel, P., Sedlar, S., Lopes, B. J., Velut, S., Khazem, S., & Moreau, T. (2024).** The largest EEG-based BCI reproducibility study for open science: the MOABB benchmark. *arXiv preprint arXiv:2404.15319*.

### Classical, Riemannian & SSVEP Decoders
9. **Barachant, A., Bonnet, S., Congedo, M., & Jutten, C. (2012).** Multiclass Brain–Computer Interface Classification by Riemannian Geometry. *IEEE Transactions on Biomedical Engineering (TBME)*, 59(4), 920–928.
10. **Chen, X., Wang, Y., Gao, S., Jung, T.-P., & Gao, X. (2015).** Filter Bank Canonical Correlation Analysis for Implementing a High-Speed SSVEP-Based Brain–Computer Interface. *Journal of Neural Engineering*, 12(4), 046008. (FBCCA)
11. **Nakanishi, M., Wang, Y., Chen, X., Wang, Y.-T., Gao, X., & Jung, T.-P. (2018).** Enhancing Detection of SSVEPs for a High-Speed Brain Speller Using Task-Related Component Analysis. *IEEE TBME*, 65(1), 104–112. (TRCA / eTRCA)
12. **Liu, B., Chen, X., Shi, N., Wang, Y., Gao, S., & Gao, X. (2021).** Improving the Performance of Individually Calibrated SSVEP-BCI by Task-Discriminant Component Analysis. *IEEE TNSRE*, 29, 1998–2007. (TDCA)

### Compact Deep Learning & EEG Foundation Models
13. **Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018).** EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
14. **Song, Y., Zheng, Q., Liu, B., & Gao, X. (2023).** EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization. *IEEE TNSRE*, 31, 710–719.
15. **Altaheri, H., Muhammad, G., & Alsulaiman, M. (2023).** Physics-Informed Attention Temporal Convolutional Network for EEG-Based Motor Imagery Classification. *IEEE Transactions on Industrial Informatics*, 19(2), 2249–2258. (ATCNet)
16. **Chen, J., Zhang, Y., Pan, Y., Xu, P., & Guan, C. (2023).** A Transformer-based deep neural network model for SSVEP classification. *Neural Networks*, 164, 521–534. (SSVEPformer)
17. **Jiang, W.-B., Zhao, L.-M., & Lu, B.-L. (2024).** Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI. *ICLR 2024 (Spotlight)*. (LaBraM)
18. **Wang, G., Liu, W., He, Y., Xu, C., Ma, L., & Li, H. (2024).** EEGPT: Pretrained Transformer for Universal and Reliable Representation of EEG Signals. *NeurIPS 2024*.
19. **Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025).** CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding. *ICLR 2025*.

### Transfer Learning, Alignment & Test-Time Adaptation
20. **He, H., & Wu, D. (2020).** Transfer Learning for Brain–Computer Interfaces: A Euclidean Space Data Alignment Approach. *IEEE TBME*, 67(2), 399–410.
21. **Wu, D., et al. (2025).** Revisiting Euclidean Alignment for Transfer Learning in EEG-Based Brain–Computer Interfaces. *Journal of Neural Engineering* (arXiv:2025).

### Dynamic Stopping & Language-Model-Assisted BCI Communication
22. **Speier, W., Arnold, C., & Pouratian, N. (2016).** Integrating language models into classifiers for BCI communication: a review. *Journal of Neural Engineering*, 13(3), 031002.
23. **Ahmadi, S., Desain, P., & Thielen, J. (2024).** A Bayesian dynamic stopping method for evoked response brain-computer interfacing. *Frontiers in Human Neuroscience*, 18, 1340595.
