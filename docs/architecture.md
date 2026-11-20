# Architecture

## Overview

NeuroBridge is organized as a layered research-to-application pipeline:

1. **Research layer** (`research/`) — literature, gap, hypotheses, protocols
2. **Data layer** (`datasets/`) — dataset rules + metadata sidecars
3. **Signal layer** (`eeg/`) — acquisition, preprocessing, artifact detection, visualization
4. **Paradigm layer** (`paradigms/`) — P300, SSVEP, motor imagery implementations
5. **Model layer** (`models/`) — baselines, training, evaluation
6. **Application layer** (`communicator/`) — frontend UI + backend services
7. **Hardware layer** (`hardware/`) — amplifier setup and device integration

## Data Flow

```
EEG hardware → eeg/acquisition → eeg/preprocessing → paradigms
             → models (decode) → communicator (real-time output)
```

## Interfaces (canonical recording dict)

The `eeg` and `models` layers exchange a plain dict:

```
signal        (n_channels, n_samples)     # or "epochs" (n_epochs, n_ch, n_times)
sfreq         float
ch_names      list[str]
onsets        (n_stimuli,)               # sample indices (continuous input)
codes         (n_stimuli,)               # 1..6 columns, 7..12 rows
target        (n_stimuli,) bool          # did the flash contain the target char
char_id       (n_stimuli,) int           # which character epoch
rep           (n_stimuli,) int           # repetition index
char_labels   (n_chars,) str
n_reps        int
matrix        6x6 ndarray
```

`models.training.build_epochs` turns this into filtered epochs with aligned
metadata; `models.training.run_pipeline` trains and evaluates a decoder.

## Character decision

Per character, average the target score for each of the 12 row/column codes over
the available repetitions, take the highest-scoring column (codes 1–6) and row
(codes 7–12), and read the matrix intersection
(`paradigms/p300/speller.py`).

## P300 module dependency diagram

```
eeg.preprocessing ─┐
eeg.epochs ────────┼─> models.training ─> models.xdawn_lda ─> models.evaluation
eeg.synthetic ─────┘                                   │
paradigms.p300.speller <───────────────────────────────┘
        ▲
        └────────────── communicator.backend
```
