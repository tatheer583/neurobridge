"""Typed cross-layer data contracts matching docs/architecture.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class EEGChunk:
    """Raw continuous EEG chunk arriving from StreamLSL or live hardware."""

    samples: np.ndarray  # shape: (n_channels, n_samples), float32, microvolts
    timestamps: np.ndarray  # shape: (n_samples,), float64, lsl.local_clock()
    sfreq: float
    channel_names: tuple[str, ...]
    markers: list[tuple[float, str]] = field(default_factory=list)
    source_mode: Literal["lsl_replay", "hardware_live"] = "lsl_replay"


@dataclass(frozen=True)
class EpochPacket:
    """Single causally filtered and aligned EEG epoch bound to a paradigm stimulus."""

    paradigm: Literal["p300", "ssvep", "mi"]
    data: np.ndarray  # shape: (n_channels, n_times), float32
    epoch_id: int
    trial_id: int
    repetition_idx: int
    stimulus_code: str
    artifact_score: float
    t_epoch_close: float


@dataclass(frozen=True)
class DecoderOutput:
    """Model logits plus calibrated probabilities and timing telemetry."""

    epoch_id: int
    trial_id: int
    model_name: str
    raw_logits: np.ndarray
    calibrated_probs: np.ndarray
    temperature: float
    uncertainty_entropy: float
    inference_ms: float


@dataclass(frozen=True)
class LatencyBreakdown:
    """Per-stage wall-clock latency measurements in milliseconds."""

    lsl_fetch: float
    preprocess_oea: float
    decode_calibrate: float
    bds_lm_fusion: float

    @property
    def total_e2e(self) -> float:
        return self.lsl_fetch + self.preprocess_oea + self.decode_calibrate + self.bds_lm_fusion


@dataclass(frozen=True)
class CommunicatorEvent:
    """Real-time decision event dispatched from communicator/backend to frontend."""

    trial_id: int
    repetition_k: int
    decision: Literal["continue", "emit", "abstain"]
    selected_symbol: str | None
    symbol_posteriors: dict[str, float]
    lm_prior_weight_alpha: float
    decoder_temperature_tau: float
    text_buffer: str
    latency_breakdown: LatencyBreakdown
