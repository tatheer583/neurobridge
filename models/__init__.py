"""Model layer: baselines, PyTorch/Braindecode trainers, calibration, and evaluation."""

from .evaluation import (
    accuracy_vs_repetitions,
    character_accuracy,
    decode_characters,
    information_transfer_rate,
    single_trial_auc,
)
from .training import build_epochs, run_pipeline
from .xdawn_lda import XdawnLDA

__all__ = [
    "XdawnLDA",
    "accuracy_vs_repetitions",
    "build_epochs",
    "character_accuracy",
    "decode_characters",
    "information_transfer_rate",
    "run_pipeline",
    "single_trial_auc",
]
