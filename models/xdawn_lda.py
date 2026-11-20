"""xDAWN spatial filtering + linear discriminant analysis.

xDAWN (Rivet et al., 2009) learns spatial filters that maximize the
signal-to-signal-plus-noise ratio of the evoked response. Applied to P300 epochs
and combined with LDA, it is a strong, low-data baseline.
"""

from __future__ import annotations

import numpy as np


class XdawnLDA:
    """xDAWN spatial filter followed by regularized LDA.

    Parameters
    ----------
    n_components : int
        Number of xDAWN spatial filters.
    sfreq : float
        Sampling rate of the epochs (only used to build MNE metadata).
    ch_names : list of str or None
        Channel names; defaults to ``EEG0..EEG{n-1}``.
    reg : str or None
        Covariance regularization passed to MNE's ``Xdawn``.
    """

    def __init__(
        self,
        n_components=4,
        sfreq=240.0,
        ch_names=None,
        reg="ledoit_wolf",
        correct_overlap=False,
    ):
        self.n_components = int(n_components)
        self.sfreq = float(sfreq)
        self.ch_names = list(ch_names) if ch_names is not None else None
        self.reg = reg
        # Overlap correction assumes contiguous stimuli; for independently cut
        # epochs it distorts the filters, so it is off by default.
        self.correct_overlap = bool(correct_overlap)
        self.xdawn_ = None
        self.clf_ = None

    def _to_epochs(self, X):
        import mne

        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError(f"X must be (n_epochs, n_channels, n_times), got {X.shape}")
        n_ch = X.shape[1]
        if self.ch_names is not None and len(self.ch_names) == n_ch:
            names = self.ch_names
        else:
            names = [f"EEG{i}" for i in range(n_ch)]
        info = mne.create_info(names, self.sfreq, ch_types="eeg", verbose=False)
        n = X.shape[0]
        events = np.column_stack(
            [np.arange(n), np.zeros(n, dtype=int), np.zeros(n, dtype=int)]
        )
        return mne.EpochsArray(X, info, events=events, tmin=0.0, verbose=False)

    def _features(self, epochs):
        filtered = self.xdawn_.transform(epochs)
        data = filtered.get_data() if hasattr(filtered, "get_data") else np.asarray(filtered)
        return np.asarray(data).reshape(data.shape[0], -1)

    def fit(self, X, y):
        import mne
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

        y = np.asarray(y).astype(int)
        if len(np.unique(y)) < 2:
            raise ValueError("XdawnLDA.fit requires both target and non-target epochs")
        epochs = self._to_epochs(X)
        self.xdawn_ = mne.preprocessing.Xdawn(
            n_components=self.n_components,
            reg=self.reg,
            correct_overlap=self.correct_overlap,
        )
        self.xdawn_.fit(epochs, y)
        feats = self._features(epochs)
        self.clf_ = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self.clf_.fit(feats, y)
        return self

    def decision_function(self, X):
        if self.clf_ is None:
            raise RuntimeError("XdawnLDA is not fitted")
        return self.clf_.decision_function(self._features(self._to_epochs(X)))

    def predict_proba(self, X):
        if self.clf_ is None:
            raise RuntimeError("XdawnLDA is not fitted")
        return self.clf_.predict_proba(self._features(self._to_epochs(X)))

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)
