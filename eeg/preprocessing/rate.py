"""Causal FIR sample-rate conversion with a persistent output clock."""

from fractions import Fraction

import numpy as np
from scipy.signal import firwin, upfirdn


class CausalResampler:
    """Emit times k / target strictly before the end of each input block.

    No centering, reflection, look-ahead or extrapolated tail. The linear-phase
    FIR delay remains in the signal, so stimulus timestamps stay on the original
    clock. Start a fresh instance for each discontinuous run.
    """

    def __init__(self, source: float, target: float, n_channels: int):
        if not np.isfinite([source, target]).all() or min(source, target, n_channels) <= 0:
            raise ValueError("Expected positive finite rates and channel count")
        ratio = Fraction(str(target)) / Fraction(str(source))
        self.up, self.down = ratio.numerator, ratio.denominator
        factor = max(self.up, self.down)
        if factor > 1000:
            raise ValueError("Unsupported sample-rate ratio, use native rate")
        self.delay_s = 10 * factor / (source * self.up) if factor > 1 else 0.0
        self.taps = (
            firwin(20 * factor + 1, 1 / factor, window=("kaiser", 5.0)) * self.up
            if factor > 1
            else np.ones(1)
        )
        self._history = np.empty((n_channels, 0))

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(self._history) or not np.isfinite(x).all():
            raise ValueError("Expected finite channel-by-time samples")
        if not x.shape[1] or self.up == self.down:
            return x.copy()
        # History begins on a multiple of down, so the polyphase filter
        # always resumes at the correct phase, even for single-sample calls.
        block = np.concatenate([self._history, x], axis=1)
        filtered = upfirdn(self.taps, block, up=self.up, down=self.down, axis=1)
        start = (self._history.shape[1] * self.up + self.down - 1) // self.down
        stop = (block.shape[1] * self.up + self.down - 1) // self.down
        memory = (len(self.taps) - 1 + self.up - 1) // self.up
        discard = max(0, (block.shape[1] - memory) // self.down) * self.down
        self._history = block[:, discard:].copy()
        return filtered[:, start:stop].copy()
