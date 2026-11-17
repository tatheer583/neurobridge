# NeuroBridge 🧠

A modular brain–computer interface (BCI) research and communication platform.

NeuroBridge brings together EEG signal acquisition, classic BCI paradigms
(P300, SSVEP, motor imagery), machine-learning decoders, and a real-time
communicator application into one reproducible research workflow.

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

## Getting Started

```bash
git clone <repo-url>
cd neurobridge
# TODO: environment setup (Python venv / conda)
```

## Documentation

- [Architecture](docs/architecture.md)
- [Safety](docs/safety.md)
- [Roadmap](docs/roadmap.md)

## License

MIT — see [LICENSE](LICENSE).
