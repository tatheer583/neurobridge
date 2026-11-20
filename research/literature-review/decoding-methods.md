# Decoding Methods — Notes

Practical notes for the NeuroBridge P300 decoder. Keep implementation-relevant
details here; cite papers in `p300-speller-review.md`.

## 1. Preprocessing

- **Band-pass:** 0.1–20 Hz (broad, keeps P300 + slow components) or 0.5–8 Hz
  (aggressive, Krusienski 2006). NeuroBridge default: **0.1–20 Hz**, then optional
  **1–10 Hz** for xDAWN.
- **Notch:** 50/60 Hz if line noise present.
- **Downsample:** 240 Hz → ~20–64 Hz after low-pass (P300 energy < 10 Hz). Keeps
  epochs small and speeds training.
- **Epoch window:** 0 to 600–800 ms post-stimulus (P300 peaks 250–500 ms).
- **Baseline correction:** subtract pre-stimulus mean (−200–0 ms).
- **Reject:** amplitude threshold (e.g. ±100 µV) and/or robust (MAD) z-score.
- **Normalization:** per-channel standardization; xDAWN does not require it but LDA
  benefits.

## 2. xDAWN (Rivet et al. 2009)

- Models the recorded signal as `X = D·Aᵀ + noise`, where `D` is a Toeplitz matrix
  of the stimulus (target) signal and `A` unknown evoked response.
- Solves a generalized eigenvalue problem to find spatial filters `U` maximizing
  the signal-to-signal-plus-noise ratio (SSNR) of the evoked response.
- Output: `U` (C × n_filters). Apply `U` to epochs, then concatenate filtered
  channels over time as features for LDA.
- Typical `n_filters = 4`. MNE: `mne.preprocessing.Xdawn(n_components=4)`.
- **Why it works:** projects away non-P300 activity while preserving the target ERP
  topography; strong with limited calibration data.

## 3. Classifiers

| Model | Params | Data need | Notes |
| --- | --- | --- | --- |
| LDA / Bayesian LDA | low | low | standard on xDAWN features; fast |
| SWLDA | low | low–med | stepwise feature selection; classic |
| SVM (linear/RBF) | med | med | good with channel selection |
| EEGNet | ~1–2k | med–high | Keras/TF; best with more trials |
| Riemannian TS + LR | low | low–med | covariance geometry; cross-session robust |

## 4. Evaluation protocol (avoid leakage)

- Split **by character epoch**, not by flash. All 180 flashes of a character stay
  together (train on chars, test on held-out chars).
- Report single-trial AUC (target vs. non-target) **and** character accuracy.
- Also report accuracy vs. number of repetitions (1..15) to expose the
  speed/accuracy curve and enable dynamic stopping.
- Compare against chance: 2.8% character accuracy for 36 classes.

## 5. Reproducibility notes

- Fix random seeds for splits and any stochastic classifier.
- Store hyperparameters in a JSON/YAML sidecar next to results in `experiments/`.
- Log dataset version + license + preprocessing parameters with every run.
