# Hypotheses

> Each hypothesis links to an experiment protocol in `research/experiment-protocols/`.

## H1 — xDAWN+LDA baseline matches published P300 results

- **Statement:** An xDAWN (4 components) + LDA pipeline, trained on the 85 training
  characters of BCI Competition III Data Set II and tested on the 100 test
  characters, reaches single-trial AUC ≥ 0.80 and character accuracy ≥ 85% with 15
  repetitions, for both subjects.
- **Rationale:** See `research-gap.md`; xDAWN+LDA is a strong classical P300 decoder
  (Rivet et al. 2009) and a fair reproducibility anchor.
- **Test:** Protocol `P1_bci3ds2_baseline`; dataset BCI Comp III DS2; metrics AUC,
  character accuracy, accuracy vs. repetitions.
- **Status:** proposed

## H2 — Character accuracy rises with repetitions following a diminishing curve

- **Statement:** Character accuracy increases monotonically with the number of
  stimulus repetitions, with the largest gains in repetitions 1–5 and diminishing
  returns after ~10.
- **Rationale:** Averaging reduces noise (√N improvement in SNR) but P300 repeats
  with adaptation/habituation.
- **Test:** Evaluate the H1 model at repetitions 1..15; plot accuracy and ITR.
- **Status:** proposed

## H3 — Cross-dataset transfer degrades but remains usable

- **Statement:** A decoder trained on healthy subjects (BCI Comp III DS2) applied to
  ALS patients (BNCI 2014-008) will lose < 20 percentage points of character accuracy
  relative to within-dataset performance, after the same preprocessing.
- **Rationale:** Clinical populations show altered ERP morphology and more artifacts.
- **Test:** Protocol `P3_cross_dataset`; metrics character accuracy, AUC.
- **Status:** proposed

## H4 — LLM post-correction improves word-level output

- **Statement:** Passing raw speller output through an LLM post-correction step
  improves word-level (and sentence-level) accuracy versus raw character output at
  the same repetition count.
- **Rationale:** Lebedev et al. 2025; Chandravadia et al. 2025.
- **Test:** Protocol `P4_llm_postcorrection`; metrics word accuracy, character error
  rate before/after correction.
- **Status:** proposed

## Hypothesis Log

| ID | Statement | Status   | Result |
|----|-----------|----------|--------|
| H1 | xDAWN+LDA ≥ 85% char acc on BCI3 DS2 (15 reps) | proposed | — |
| H2 | Accuracy rises with repetitions, diminishing returns | proposed | — |
| H3 | Cross-dataset transfer loses < 20 pts | proposed | — |
| H4 | LLM post-correction improves word accuracy | proposed | — |
