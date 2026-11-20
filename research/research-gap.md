# Research Gap

> Status: draft v1 — update as experiments run.

## Identified Gap

Most open P300-speller work optimizes a single piece (paradigm, decoder, or UI) on a
single dataset. There is a lack of **reproducible, end-to-end reference pipelines**
that run the same preprocessing → decoder → character-decision → communication UI
across multiple public datasets (healthy and clinical), and that expose the
**accuracy/speed trade-off** (repetitions vs. character accuracy vs. ITR) in a
comparable way.

NeuroBridge targets this gap: a **modular, open, end-to-end P300 communication
platform** where the decoder (xDAWN+LDA baseline, EEGNet as extension) and the
communicator UI are reusable and evaluated the same way on BCI Competition III
Data Set II and BNCI 2014-008 (ALS).

## Why It Matters

- **Patients** with ALS / locked-in syndrome need usable communication; single-paper
  results rarely translate because preprocessing and protocols differ.
- **Researchers** waste time re-implementing pipelines; a shared reference shortens
  the path from paper to working system.
- **Reproducibility** is a stated problem in the field (dataset formats and protocols
  vary widely — see the 2022 "Merging P300 speller datasets" study).
- A common evaluation harness makes **cross-dataset generalization** measurable,
  which is the real deployment bottleneck (inter-subject / cross-session variability).

## Evidence

- RC spellers reach ~97.6% character accuracy offline, but practical speed is only
  ~1–2 words/min (Novais & Leal 2025 review).
- Gains from alternative flashing paradigms are **not significant** once language
  models + dynamic stopping are used (Chandravadia et al. 2025, PLOS ONE).
- LLM post-correction substantially repairs noisy speller output (Lebedev et al. 2025).
- Cross-dataset comparison is hampered by inconsistent formats/protocols
  (Perspectives & Pitfalls study, Frontiers in Neuroergonomics 2022).
- Full notes: `research/literature-review/`.

## Existing Solutions & Limitations

| Solution | Limitation |
| -------- | ---------- |
| Single-paper P300 speller code | one dataset, one paradigm, hard to reproduce |
| BCI competition baselines | offline only, no end-user communication app |
| EEGNet / ARL EEGModels | model only, no acquisition→UI pipeline |
| Commercial BCI spellers | closed source, expensive, not research-reproducible |
| NeuroBridge (this project) | must validate generalization across datasets (planned) |

## Gap Statement (one line)

> An open, modular, end-to-end P300 communication platform that evaluates the same
> reproducible pipeline across healthy and clinical public datasets, exposing the
> accuracy/speed trade-off and enabling LLM post-correction.
