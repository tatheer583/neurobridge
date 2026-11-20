"""Model layer: decoders, training, and evaluation."""

from .xdawn_lda import XdawnLDA
from .evaluation import (
    single_trial_auc,
    decode_characters,
    character_accuracy,
    accuracy_vs_repetitions,
    information_transfer_rate,
)
from .training import build_epochs, run_pipeline

__all__ = [
    "XdawnLDA",
    "single_trial_auc",
    "decode_characters",
    "character_accuracy",
    "accuracy_vs_repetitions",
    "information_transfer_rate",
    "build_epochs",
    "run_pipeline",
]
