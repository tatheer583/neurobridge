# Architecture

## NeuroBridge 2.0 · Current runtime boundaries

The portable board is a single HTML file. The assisted workspace runs separately on loopback with `neurobridge assist`. It serves a bilingual interface from `communicator/workspace/` and a read-only capability description at `/api/v2/capabilities`. The browser owns draft text, undo, review and switch navigation. Both language dictionaries ship with the initial page. A content security policy disallows outgoing fetches and socket connections from the workspace. There is no message submission endpoint.

The research dashboard runs under `neurobridge serve`. Its speller uses synthetic scores. The EEG experiments run separately on recordings. See [research limitations](phase-2.md) and [workspace instructions](../communicator/README.md#communication-workspace).

## Earlier research design

The remainder of this document records the original research design. Shared processing across recorded and physical streams, end-to-end latency goals, runtime safeguards, language model integration and hardware support are proposals that require independent validation. The current LSL consumer supports replay only.

### Pipeline Layers

1. **Research layer** (`research/`) — literature synthesis, gap definition, falsifiable hypotheses (`H1`–`H4`), and reproducible protocols (`EXP-01`, `EXP-02`)
2. **Data layer** (`datasets/`) — dataset storage rules, MOABB / public dataset registry, and JSON/YAML metadata sidecars
3. **Signal layer** (`eeg/`) — `MNE-LSL` stream acquisition, strictly causal stateful preprocessing, artifact gating, recursive online alignment (`OEA`/`ORA`), and diagnostics visualization
4. **Paradigm layer** (`paradigms/`) — P300, SSVEP, and Motor Imagery stimulus/epoching abstractions and trial schedulers
5. **Model layer** (`models/`) — unified decoder wrappers (`pyRiemann`, `Braindecode`, EEG foundation models), online test-time adaptation (`OTTA`), uncertainty calibration ($\tau_t$ / conformal risk), and evaluation metrics
6. **Application layer** (`communicator/`) — real-time backend (Bayesian Dynamic Stopping + local bounded LLM prior engine + WebSocket API) and interactive AAC frontend UI
7. **Hardware layer** (`hardware/`) — amplifier configuration, LSL bridge scripts, impedance/safety checklists

---

## Module Dependency Diagram

```mermaid
flowchart LR
    subgraph Sources["Signal Sources (Hardware-Parity LSL Bus)"]
        DS["Public Datasets\n(MOABB / datasets/)"] -->|"MNE-LSL PlayerRaw"| LSL["Lab Streaming Layer\n(EEG + Marker Streams)"]
        HW["EEG Hardware\n(hardware/integration/)"] -->|"BrainFlow / Device LSL"| LSL
    end

    subgraph Signal["Signal Layer (eeg/)"]
        LSL --> ACQ["eeg/acquisition/\nStreamLSL RingBuffer"]
        ACQ --> PREP["eeg/preprocessing/\nCausal IIR + OEA/ORA"]
        PREP --> ART["eeg/artifact_detection/\nCausal Quality Gate"]
        PREP --> VIZ["eeg/visualization/\nLive PSD / ERP / Reliability"]
    end

    subgraph Paradigm["Paradigm Layer (paradigms/)"]
        ART --> P300["paradigms/p300/"]
        ART --> SSVEP["paradigms/ssvep/"]
        ART --> MI["paradigms/motor_imagery/"]
    end

    subgraph Models["Model & Calibration Layer (models/)"]
        P300 & SSVEP & MI --> DEC["models/baselines & training/\nRiemannian | CNN | EEG-FM"]
        DEC --> OTTA["Online TTA + Calibration\n(AdaBN + Temp/Conformal)"]
        OTTA --> EVAL["models/evaluation/\nAUROC, ECE, Utility, Latency"]
    end

    subgraph App["Communicator Layer (communicator/)"]
        OTTA --> BDS["communicator/backend/\nBayesian Dynamic Stopping"]
        LLM["Local Causal LM Engine\n(Async KV-Cache Prior)"] <-->|"Bounded α_t Fusion"| BDS
        BDS <-->|"WebSocket JSON"| UI["communicator/frontend/\nReal-Time AAC Speller UI"]
    end

    EVAL --> EXP["experiments/\nresults/ & reports/"]
```

---

## Strict Causality Boundary Rule

To prevent offline-to-online data leakage (see [`research/literature-review/03-datasets-benchmarks-and-evaluation.md`](../research/literature-review/03-datasets-benchmarks-and-evaluation.md)):

- Every signal-processing transformer in `eeg/preprocessing/` MUST declare an explicit flag `causal: bool`.
- **Production / Online LSL path (`causal=True`):** Only stateful causal filters (`scipy.signal.sosfilt` with persistent `zi`) and strictly recursive alignment (`OEA`/`ORA` updating $\hat{R}_t$ from past samples $1 \dots t$) are permitted.
- **Offline Leakage-Audit path (`causal=False`):** Non-causal `filtfilt` and whole-session Batch EA are isolated solely for `EXP-01` ablation auditing (`H1`) and are blocked at runtime by an assertion guard inside `communicator/backend/`.

---

## Core Layer Interfaces (Data Schemas)

All cross-layer payloads use typed immutable Python dataclasses / Pydantic models so modules remain independently unit-testable in `tests/`:

### 1. `EEGChunk` (`eeg/acquisition/` → `eeg/preprocessing/`)
```python
@dataclass(frozen=True)
class EEGChunk:
    samples: np.ndarray          # shape: (n_channels, n_samples), float32, microvolts
    timestamps: np.ndarray       # shape: (n_samples,), float64, lsl.local_clock()
    sfreq: float                 # sampling rate in Hz (e.g., 250.0)
    channel_names: tuple[str, ...]
    markers: list[tuple[float, str]]  # (lsl_timestamp, event_code)
    source_mode: Literal["lsl_replay", "hardware_live"]
```

### 2. `EpochPacket` (`paradigms/` → `models/`)
```python
@dataclass(frozen=True)
class EpochPacket:
    paradigm: Literal["p300", "ssvep", "mi"]
    data: np.ndarray             # shape: (n_channels, n_times), causally filtered & aligned
    epoch_id: int
    trial_id: int                # groups multiple flashes/windows for one symbol
    repetition_idx: int          # 1-indexed sequence/window step k
    stimulus_code: str           # e.g., "row_3", "col_2", "freq_10.4Hz", "left_hand"
    artifact_score: float        # [0.0 clean .. 1.0 severe artifact]
    t_epoch_close: float         # lsl.local_clock() timestamp when last sample arrived
```

### 3. `DecoderOutput` (`models/` → `communicator/backend/`)
```python
@dataclass(frozen=True)
class DecoderOutput:
    epoch_id: int
    trial_id: int
    model_name: str              # e.g., "xdawn_rg_ora", "eegnet_oea", "labram_ft"
    raw_logits: np.ndarray       # shape: (n_classes,)
    calibrated_probs: np.ndarray # shape: (n_classes,), temperature/conformal calibrated
    temperature: float           # active calibration τ_t
    uncertainty_entropy: float   # Shannon entropy H(p)
    inference_ms: float          # wall-clock forward + calibration time
```

### 4. `CommunicatorEvent` (`communicator/backend/` → `communicator/frontend/` over WebSocket)
```json
{
  "trial_id": 14,
  "repetition_k": 3,
  "decision": "emit",
  "selected_symbol": "E",
  "symbol_posteriors": {"E": 0.91, "A": 0.04, "I": 0.02},
  "lm_prior_weight_alpha": 0.42,
  "decoder_temperature_tau": 1.38,
  "text_buffer": "PLEASE ",
  "latency_breakdown_ms": {
    "lsl_fetch": 11.2,
    "preprocess_oea": 2.4,
    "decode_calibrate": 6.8,
    "bds_lm_fusion": 3.1,
    "total_e2e": 23.5
  }
}
```

---

## Target Latency Budget (`< 100 ms` Hard Ceiling)

| Stage | Target (p95) | Hard Limit |
| :--- | :---: | :---: |
| `StreamLSL` chunk fetch | ≤ 20 ms | 30 ms |
| Stateful causal filter + `OEA/ORA` + artifact gate | ≤ 5 ms | 10 ms |
| Decoder forward pass + calibration | ≤ 25 ms | 40 ms |
| BDS + cached LLM prior fusion + WS dispatch | ≤ 10 ms | 20 ms |
| **Total End-to-End** | **≤ 60 ms** | **< 100 ms** |

> **Asynchronous LM Rule:** Local causal LLM next-character probability distributions are pre-computed asynchronously on each emitted character during the inter-symbol pause (`1.0–1.5 s`), keeping per-flash fusion strictly $O(|V|)$ (`< 5 ms`).
