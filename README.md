# NeuroBridge 🧠

A modular, causality-enforced brain–computer interface (BCI) research, multi-platform benchmarking, and real-time Brain-to-LLM communication platform.

NeuroBridge unifies multi-platform EEG dataset ingestion (**NEMAR, BNCI Horizon 2020, PhysioNet, Zenodo, GigaDB/OpenBMI, Tsinghua, OpenNeuro BIDS, Hugging Face Hub, Kaggle**), hardware-parity `MNE-LSL` streaming, strictly causal preprocessing and Online Euclidean Alignment (`OEA`), classical/Riemannian/deep/foundation decoders, **Temperature-Calibrated Bayesian Dynamic Stopping (BDS)**, and **agency-preserving Brain-to-LLM AAC communication**.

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
├── research/          # Literature review, research gap, hypotheses (H1-H4), protocols (EXP-01/02)
├── datasets/          # Dataset rules + multi-platform JSON sidecars (raw EEG stays git-ignored)
├── eeg/               # Multi-platform CLI & connectors, MNE-LSL replay, causal filters & OEA, quality gate
├── paradigms/         # Unified causal epoch loaders across P300, SSVEP, and Motor Imagery
├── models/            # Riemannian/FBCCA baselines, PyTorch Braindecode trainers, calibration, stats
├── communicator/      # BDS + bounded LM engine, FastAPI/WebSocket server, interactive Web UI
├── experiments/       # Subject-level CSVs, Wilcoxon stats JSON, publication PNGs, benchmark report
├── hardware/          # Acquisition setup and device LSL integration
├── docs/              # Architecture, typed data contracts, safety, roadmap
└── tests/             # Causality proofs, calibration, agency, and API tests
```

## Quick Setup & Modern CLI (Python 3.11 + `uv`)

```bash
git clone https://github.com/tatheer583/neurobridge.git
cd neurobridge
cp .env.example .env

# 1. Install core BCI, Riemannian, PyTorch/Braindecode, FastAPI, and dev tools
uv sync --extra dev

# 2. List all registered datasets across NEMAR, BNCI, PhysioNet, Zenodo, GigaDB, Tsinghua & HF
uv run neurobridge data list

# 3. Collect curated real EEG cohorts across 5 public platforms (~1.27 GB total)
uv run neurobridge data download --multi-platform

# 4. Train & benchmark decoders across P300 (Clinical ALS + Healthy), Motor Imagery, and SSVEP
uv run neurobridge train --epochs 12

# 5. Launch the live FastAPI + WebSocket Communicator & Analytics Dashboard
uv run neurobridge serve --port 8000

# 6. Run Ruff lint & strict causality/API test suite
uv run ruff check eeg paradigms models communicator tests
uv run pytest
```

## Documentation

- [Literature Review](research/literature-review/README.md)
- [Research Gap](research/research-gap.md) & [Hypotheses](research/hypotheses.md)
- [Experiment Protocols (`EXP-01` & `EXP-02`)](research/experiment-protocols/protocol-01-offline-cross-subject-benchmark.md)
- [Empirical Benchmark Report](experiments/reports/benchmark_report.md)
- [Architecture & Data Contracts](docs/architecture.md)
- [Safety](docs/safety.md) & [Roadmap](docs/roadmap.md)

## License

MIT — see [LICENSE](LICENSE).
