# NeuroBridge 🧠

A modular **brain–computer interface (BCI)** research and communication platform.
NeuroBridge brings together EEG signal acquisition, classic BCI paradigms
(P300, SSVEP, motor imagery), machine-learning decoders, and a real-time
communicator application into one reproducible research workflow.

The first fully implemented path is an **end-to-end P300 speller**: EEG
preprocessing → epoch extraction → xDAWN + LDA decoding → row/column character
decision → browser communicator.

## Status

| Layer | What exists |
| --- | --- |
| `research/` | Literature review, research gap, hypotheses |
| `datasets/` | Rules + metadata layout (raw data stays local) |
| `eeg/` | Filtering, resampling, epoching, synthetic generator, BCI-III loader |
| `paradigms/p300/` | 6×6 matrix, stimulus sequence, character decoding |
| `models/` | xDAWN + LDA decoder, metrics (AUC, char accuracy, ITR) |
| `experiments/` | End-to-end baseline runner + saved results |
| `communicator/` | FastAPI backend + browser speller UI (demo mode) |
| `tests/` | 7 unit/integration tests (all passing) |

Still hardware-dependent / planned: live acquisition, SSVEP & motor imagery,
EEGNet, LLM post-correction, cross-dataset validation.

## Quickstart

```powershell
# from the repo root
.venv\Scripts\Activate.ps1          # venv already created; or: python -m venv .venv
pip install -r requirements.txt

# run the tests
python -m pytest tests -q

# end-to-end baseline on synthetic data (no dataset needed)
python experiments/run_baseline.py --dataset synthetic --n-train 60 --n-test 30

# launch the communicator (opens at http://127.0.0.1:8000)
uvicorn communicator.backend.app:app --port 8000
```

### Using a real dataset

Download **BCI Competition III Data Set II** (Wadsworth P300) from
<https://www.bbci.de/competition/iii/> (registration required) and run:

```powershell
python experiments/run_baseline.py --dataset bci3ds2 `
  --train-file data\Subject_A_Train.mat --test-file data\Subject_A_Test.mat
```

Raw EEG files are git-ignored — never commit them.

## Project Structure

```
neurobridge/
├── research/          # Literature review, research gap, hypotheses, protocols
├── datasets/          # Dataset rules + metadata (raw data stays local, not in git)
├── eeg/               # Signal pipeline: acquisition → preprocessing → artifacts → viz
├── paradigms/         # P300, SSVEP, motor imagery experiment code
├── models/            # Baselines, training, evaluation
├── communicator/      # Real-time BCI communicator (frontend + backend)
├── experiments/       # Results and reports
├── hardware/          # Acquisition setup and device integration
├── docs/              # Architecture, safety, roadmap
└── tests/             # Unit and integration tests
```

## Pipeline

```
EEG hardware (or synthetic/BCI-III data)
  → eeg/preprocessing  (notch, 0.1–20 Hz band-pass, resample)
  → eeg/epochs         (−0.2–0.8 s epochs, baseline correction)
  → models/xdawn_lda   (xDAWN spatial filters + regularized LDA)
  → paradigms/p300     (15 reps × 12 stimuli → best row ∩ column)
  → communicator       (browser speller: sequence animation + decoded character)
```

## Documentation

- [Architecture](docs/architecture.md)
- [Safety](docs/safety.md)
- [Roadmap](docs/roadmap.md)
- [Literature review](research/literature-review/p300-speller-review.md)
- [Decoding methods](research/literature-review/decoding-methods.md)
- [Research gap](research/research-gap.md) · [Hypotheses](research/hypotheses.md)

## License

MIT — see [LICENSE](LICENSE).
