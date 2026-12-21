# Roadmap

## NeuroBridge 2.0

The repository audit and [baseline repairs](phase-2.md) precede the [Phase 3 manual workspace](../communicator/README.md#communication-workspace). A manual session supports English and Urdu, grouped switch input, screen display and local speech when a suitable device voice is available. The single-file board stays available as a fallback.

**Phase 4 prototype** · [Eye typing](phase-4.md) adds opt-in camera preview, blink practice, personal gaze calibration and four large choices for English and Urdu. The [recording inventory](../datasets/README.md#verified-local-collection) covers the existing EEG experiments independently. The manual workspace remains camera-free.

Future work includes physical camera and participant evaluation, evaluated voice packs and sentence suggestions, confirmed caregiver communication, optional cloud integration and a separately validated live EEG adapter.

## Original research milestones

The numbered phases below describe the earlier EEG research track. Its completion marks do not establish hardware readiness or clinical validation.

## Phase 1 — Research Foundation
- [x] Literature review ([`research/literature-review/`](../research/literature-review/README.md))
- [x] Define research gap and publishable tracks ([`research/research-gap.md`](../research/research-gap.md))
- [x] Formulate falsifiable hypotheses `H1`–`H4` ([`research/hypotheses.md`](../research/hypotheses.md))
- [x] Write reproducible experiment protocols (`EXP-01`, `EXP-02`) ([`research/experiment-protocols/`](../research/experiment-protocols/))
- [x] Define layered architecture, causality guards, and data schemas ([`docs/architecture.md`](architecture.md))

## Phase 2 — Data & Causal Signal Pipeline
- [x] Pin Python 3.11 `uv` environment ([`pyproject.toml`](../pyproject.toml): `mne`, `mne-lsl`, `moabb`, `pyriemann`, `braindecode`, `torch`, `fastapi`, `pytest`, `ruff`)
- [x] Multi-platform dataset registry, connectors & JSON metadata sidecars across NEMAR, BNCI, PhysioNet, Zenodo, GigaDB, Tsinghua, OpenNeuro, Hugging Face & Kaggle ([`datasets/metadata/`](../datasets/metadata/), [`eeg/data/`](../eeg/data/))
- [x] Implement `eeg/acquisition/` `MNE-LSL` `PlayerLSL` replay producer & `StreamLSL` ring-buffer consumer ([`lsl_replay.py`](../eeg/acquisition/lsl_replay.py))
- [x] Implement strictly causal stateful filtering (`sosfilt`), artifact gating, and recursive shrinkage `OEA` ([`causal.py`](../eeg/preprocessing/causal.py), [`quality.py`](../eeg/artifact_detection/quality.py))
- [x] Unit tests verifying zero future leakage ([`tests/test_setup_and_causality.py`](../tests/test_setup_and_causality.py))

## Phase 3 — Paradigms
- [x] Unified causal epoch loaders across P300, SSVEP, and Motor Imagery ([`paradigms/loaders.py`](../paradigms/loaders.py))
- [x] P300 $6\times 6$ row-column flash likelihood accumulator ([`communicator/backend/bds_llm.py`](../communicator/backend/bds_llm.py))

## Phase 4 — Decoders, Alignment & Calibration (`EXP-01`)
- [x] Classical/Riemannian & zero-cal baselines (`xDAWN+RG`, `Cov+TS+LR`, `FBCCA`) ([`models/baselines/decoders.py`](../models/baselines/decoders.py))
- [x] Compact DL trainers (`EEGNet`, `ShallowFBCSPNet`, `EEG-Conformer`, `ATCNet`) & HF EEG-FM connectors ([`models/training/torch_trainer.py`](../models/training/torch_trainer.py), [`eeg/data/connectors.py`](../eeg/data/connectors.py))
- [x] Online Euclidean Alignment (`OEA`) & Temperature Scaling uncertainty calibration ([`models/calibration.py`](../models/calibration.py))
- [x] Execute multi-platform `EXP-01` benchmark (`H1`, `H2`, `H4` Healthy→ALS 8 ch transfer) & export CSVs/figures ([`experiments/reports/benchmark_report.md`](../experiments/reports/benchmark_report.md))

## Phase 5 — Real-Time Brain-to-LLM Communicator (`EXP-02`)
- [x] Implement Bayesian Dynamic Stopping (BDS) + reliability-weighted bounded LM fusion ([`communicator/backend/bds_llm.py`](../communicator/backend/bds_llm.py))
- [x] Build FastAPI + WebSocket server & dark-mode AAC Speller + Analytics Web UI ([`communicator/backend/server.py`](../communicator/backend/server.py), [`communicator/frontend/index.html`](../communicator/frontend/index.html))
- [x] Run `EXP-02` Suite A (AAC) vs. Suite B (OOV Agency Stress Test) benchmark (`p = 0.0078`, `r = -1.0` on ALS cohort)

## Phase 6 — Validation, Hardware & Publication
- [x] [Paired EXP-02 character error comparisons across both decoders and suites](../experiments/reports/phase6-policy-analysis.md) with exact signed-rank tests and Holm adjustment
- [ ] Full statistical analysis (Wilcoxon / Friedman + Holm–Bonferroni, bootstrap CIs, ALS subgroup tables)
- [ ] Manuscript draft targeting *IEEE TNSRE* or *Journal of Neural Engineering* (`experiments/reports/`)
- [ ] Optional live EEG hardware integration via BrainFlow/LSL (`hardware/integration/`) after IRB & [`docs/safety.md`](safety.md) sign-off
