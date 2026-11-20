# Roadmap

## Phase 1 — Research Foundation
- [x] Literature review (`research/literature-review/`)
- [x] Define research gap and hypotheses (`research-gap.md`, `hypotheses.md`)
- [ ] Write experiment protocols (`research/experiment-protocols/`)

## Phase 2 — Data Pipeline
- [x] Dataset selection + loader (BCI Competition III DS2) + synthetic generator
- [x] EEG preprocessing + artifact scaffolding (`eeg/`)
- [ ] Full artifact-detection module (EOG/EMG rejection, ICA)
- [ ] BNCI 2014-008 / 2015-003 loaders

## Phase 3 — Paradigms
- [x] P300 implementation (matrix, sequence, character decoding)
- [ ] SSVEP implementation
- [ ] Motor imagery implementation

## Phase 4 — Models
- [x] Baseline decoder (xDAWN + LDA)
- [x] Training pipeline + evaluation metrics (AUC, char accuracy, ITR)
- [ ] EEGNet (deep learning) comparison
- [ ] Riemannian tangent-space baseline
- [ ] LLM post-correction

## Phase 5 — Communicator
- [x] Backend services (FastAPI: matrix, decode, simulate)
- [x] Frontend UI (6×6 speller, flash animation)
- [x] Offline end-to-end demo
- [ ] End-to-end real-time demo with EEG hardware streaming

## Phase 6 — Validation & Reporting
- [ ] Full experiments + statistical analysis on public datasets
- [ ] Cross-dataset generalization (healthy → ALS)
- [ ] Reports and (optional) paper draft
