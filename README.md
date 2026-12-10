# NeuroBridge 🧠

A modular, causality-enforced brain–computer interface (BCI) research, multi-platform benchmarking, and real-time Brain-to-LLM communication platform.

NeuroBridge unifies multi-platform EEG dataset ingestion (**NEMAR, BNCI Horizon 2020, PhysioNet, Zenodo, GigaDB/OpenBMI, Tsinghua, OpenNeuro BIDS, Hugging Face Hub, Kaggle**), hardware-parity `MNE-LSL` streaming, strictly causal preprocessing and Online Euclidean Alignment (`OEA`), classical/Riemannian/deep/foundation decoders, **Temperature-Calibrated Bayesian Dynamic Stopping (BDS)**, and **agency-preserving Brain-to-LLM AAC communication**.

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
