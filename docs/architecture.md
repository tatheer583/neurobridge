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

## TODO

- [ ] Add module dependency diagram
- [ ] Define interfaces between layers (data schemas)
