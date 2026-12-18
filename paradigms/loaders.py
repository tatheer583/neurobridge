"""Unified multi-platform epoch loader for P300, Motor Imagery, and SSVEP paradigms.

Supports both strictly causal online preprocessing (``causal=True``) and zero-phase
offline reference filtering (``causal=False``, strictly for H1 leakage auditing).
"""

from __future__ import annotations

from dataclasses import dataclass

import mne
import numpy as np
from scipy.linalg import fractional_matrix_power
from scipy.signal import butter, filtfilt

from eeg.artifact_detection.quality import CausalArtifactGate
from eeg.data.registry import get_data_dir, instantiate_moabb_dataset, load_registry
from eeg.preprocessing.causal import CausalBandpassFilter, OnlineEuclideanAligner
from eeg.preprocessing.rate import CausalResampler


@dataclass
class SubjectEpochSet:
    """Preprocessed epoch tensor and metadata for one subject."""

    dataset_id: str
    paradigm: str
    subject_id: int
    X: np.ndarray  # (n_epochs, n_channels, n_times), float32, microvolts
    y: np.ndarray  # (n_epochs,), int64
    sfreq: float
    channel_names: tuple[str, ...]
    class_names: tuple[str, ...]
    artifact_scores: np.ndarray  # (n_epochs,), float32
    causal: bool


def apply_alignment(
    X: np.ndarray,
    mode: str = "none",
    prior_weight: float = 5.0,
) -> np.ndarray:
    """Apply ``none``, ``causal_oea`` (strictly online), or ``batch_ea`` (non-causal oracle)."""
    mode = mode.lower()
    if mode == "none":
        return X.astype(np.float32, copy=True)

    n_epochs, n_ch, n_times = X.shape
    if mode == "causal_oea":
        oea = OnlineEuclideanAligner(n_channels=n_ch, prior_weight=prior_weight)
        return np.stack([oea.transform_and_update(X[i]) for i in range(n_epochs)], axis=0)

    if mode == "batch_ea":
        # Non-causal oracle upper bound (He & Wu, 2020) — used ONLY for H1 leakage audit
        covs = []
        for i in range(n_epochs):
            ep = X[i].astype(np.float64)
            ep = ep - ep.mean(axis=1, keepdims=True)
            covs.append((ep @ ep.T) / float(max(n_times, 1)))
        mean_r = np.mean(covs, axis=0) + 1e-6 * np.eye(n_ch)
        inv_sqrt = np.real(fractional_matrix_power(mean_r, -0.5))
        return np.einsum("ij,njt->nit", inv_sqrt, X.astype(np.float64)).astype(np.float32)

    raise ValueError(f"Unknown alignment mode '{mode}'. Use 'none', 'causal_oea', or 'batch_ea'.")


def _non_causal_bandpass(
    data: np.ndarray, sfreq: float, l_freq: float, h_freq: float, order: int = 4
) -> np.ndarray:
    b, a = butter(order, [l_freq, h_freq], btype="bandpass", fs=sfreq)
    return filtfilt(b, a, data.astype(np.float64), axis=1).astype(np.float32)


def _extract_events_for_paradigm(
    raw: mne.io.BaseRaw,
    paradigm: str,
    event_id_map: dict[str, int] | None = None,
) -> tuple[np.ndarray, dict[str, int]]:
    """Extract MNE events from either stim channel or annotations cleanly."""
    stim_picks = mne.pick_types(raw.info, stim=True)
    events = np.empty((0, 3), dtype=int)
    if len(stim_picks) > 0:
        events = mne.find_events(raw, shortest_event=1, verbose="ERROR")
    if len(events) == 0 and len(raw.annotations) > 0:
        # Auto-numbered annotations can collide with unrelated stimulus IDs.
        # Resolve by name before interpreting any integers as class labels.
        mapping = None
        if event_id_map:
            by_name = {name.casefold(): int(code) for name, code in event_id_map.items()}
            if paradigm == "p300" and "nontarget" in by_name:
                by_name["non_target"] = by_name["nontarget"]
            mapping = {
                name: by_name[name.casefold()] for name in raw.annotations.description
                if name.casefold() in by_name
            }
            if not mapping:
                return events, event_id_map
        events, event_id_map = mne.events_from_annotations(raw, event_id=mapping, verbose="ERROR")
    if event_id_map is None:
        unique_codes = sorted(int(c) for c in np.unique(events[:, 2]) if c > 0)
        event_id_map = {str(c): c for c in unique_codes}
    return events, event_id_map


def _filter_raw_data(
    raw: mne.io.BaseRaw,
    l_freq: float,
    h_freq: float,
    notch_freq: float | None,
    causal: bool,
    target_sfreq: float | None = None,
    pick_channels: list[str] | None = None,
) -> tuple[np.ndarray, float, tuple[str, ...]]:
    """Extract EEG channels, scale to microvolts, resample if needed, and filter."""
    raw_copy = raw.copy().load_data()
    eeg_picks = mne.pick_types(raw_copy.info, eeg=True, exclude="bads")
    raw_copy.pick(eeg_picks)

    # PhysioNet EDF labels can have trailing dot padding, e.g. Cz..
    def key(name):
        return name.strip().rstrip(".").casefold()

    actual = {key(ch): ch for ch in raw_copy.ch_names}
    if len(actual) != len(raw_copy.ch_names) or "" in actual:
        raise ValueError("Ambiguous EEG channel names")
    if pick_channels is not None:
        requested = [key(ch) for ch in pick_channels]
        if not requested or len(requested) != len(set(requested)):
            raise ValueError("Expected a nonempty list of distinct EEG channels")
        missing = [name for name in pick_channels if key(name) not in actual]
        if missing:
            raise ValueError(f"Missing requested EEG channels: {missing}")
        raw_copy.pick([actual[ch] for ch in requested])

    native = float(raw_copy.info["sfreq"])
    sfreq = native if target_sfreq is None else float(target_sfreq)
    # MNE EEG data are SI volts. Never infer units from later signal amplitudes.
    if native != sfreq and not causal:
        raw_copy.resample(sfreq, verbose="ERROR")
    data = raw_copy.get_data(units="uV")
    if native != sfreq and causal:
        data = CausalResampler(native, sfreq, len(data)).process(data)

    if causal:
        filt = CausalBandpassFilter(
            sfreq=sfreq,
            l_freq=l_freq,
            h_freq=h_freq,
            n_channels=data.shape[0],
            notch_freq=notch_freq if (notch_freq and notch_freq < 0.45 * sfreq) else None,
        )
        filtered = filt.process(data)
    else:
        filtered = _non_causal_bandpass(data, sfreq=sfreq, l_freq=l_freq, h_freq=h_freq)

    return filtered, sfreq, tuple(raw_copy.ch_names)


def load_subject_epochs(
    dataset_id: str,
    subject_id: int,
    causal: bool = True,
    target_sfreq: float | None = None,
    pick_channels: list[str] | None = None,
    tmin: float | None = None,
    tmax: float | None = None,
) -> SubjectEpochSet:
    """Load and causally epoch one subject from any registered MOABB dataset."""
    data_dir = get_data_dir(create=True)
    mne.set_config("MNE_DATA", str(data_dir), set_env=True)
    registry = load_registry()
    meta = registry[dataset_id]
    ds = instantiate_moabb_dataset(meta)

    paradigm = meta.paradigm
    if paradigm == "p300":
        l_freq, h_freq = 0.5, 20.0
        tmin = 0.0 if tmin is None else tmin
        tmax = 0.8 if tmax is None else tmax
    elif paradigm == "motor_imagery":
        l_freq, h_freq = 4.0, 38.0
        tmin = 0.5 if tmin is None else tmin
        tmax = 3.5 if tmax is None else tmax
    elif paradigm == "ssvep":
        l_freq, h_freq = 6.0, 45.0
        tmin = 0.14 if tmin is None else tmin  # visual latency offset
        tmax = 1.64 if tmax is None else tmax  # 1.5s window
    else:
        raise ValueError(f"Unsupported paradigm '{paradigm}'.")

    sessions = ds.get_data(subjects=[subject_id])[subject_id]
    ds_event_id = getattr(ds, "event_id", None) or {}

    all_epochs: list[np.ndarray] = []
    all_labels: list[int] = []
    final_sfreq: float = float(target_sfreq or meta.sampling_rate_hz)
    final_ch_names: tuple[str, ...] = ()

    # Build canonical label mapping from dataset event_id
    if paradigm == "p300":
        # Standard binary P300: 0 = NonTarget, 1 = Target
        target_code = ds_event_id.get("Target", 2)
        nontarget_code = ds_event_id.get("NonTarget", 1)
        code_to_label = {int(nontarget_code): 0, int(target_code): 1}
        class_names = ("NonTarget", "Target")
    else:
        # Filter out 'rest' for standard MI if other classes exist, keep deterministic order
        ordered = sorted(ds_event_id.items(), key=lambda kv: kv[1])
        if paradigm == "motor_imagery" and len(ordered) > 2:
            non_rest = [(k, v) for k, v in ordered if k.lower() != "rest"]
            if len(non_rest) >= 2:
                ordered = non_rest
        code_to_label = {int(v): idx for idx, (_, v) in enumerate(ordered)}
        class_names = tuple(k for k, _ in ordered)

    for _sess_name, runs in sessions.items():
        for _run_name, raw in runs.items():
            orig_sfreq = float(raw.info["sfreq"])
            events, ann_map = _extract_events_for_paradigm(raw, paradigm, ds_event_id or None)

            # Fallback mapping if annotations used string keys matching ds_event_id
            active_code_to_label = dict(code_to_label)
            if not any(int(c) in active_code_to_label for c in events[:, 2]):
                if paradigm == "p300":
                    for k, v in ann_map.items():
                        kl = k.lower()
                        if "nontarget" in kl or "non_target" in kl:
                            active_code_to_label[int(v)] = 0
                        elif "target" in kl:
                            active_code_to_label[int(v)] = 1
                else:
                    for k, v in ann_map.items():
                        if k in class_names:
                            active_code_to_label[int(v)] = class_names.index(k)

            filtered, sfreq, ch_names = _filter_raw_data(
                raw,
                l_freq=l_freq,
                h_freq=h_freq,
                notch_freq=float(meta.mains_freq_hz),
                causal=causal,
                target_sfreq=target_sfreq,
                pick_channels=pick_channels,
            )
            if final_ch_names and (final_sfreq != sfreq or final_ch_names != ch_names):
                raise ValueError("Inconsistent channel order or sampling rate across runs")
            final_sfreq = sfreq
            final_ch_names = ch_names

            scale = sfreq / orig_sfreq
            start_off = int(round(tmin * sfreq))
            n_times = int(round((tmax - tmin) * sfreq))
            base_len = int(round(0.2 * sfreq))
            total_samples = filtered.shape[1]

            for sample_idx, _prev, ev_code in events:
                ev_int = int(ev_code)
                if ev_int not in active_code_to_label:
                    continue
                s0 = int(round((sample_idx - raw.first_samp) * scale)) + start_off
                s1 = s0 + n_times
                if s0 < 0 or s1 > total_samples:
                    continue
                ep = filtered[:, s0:s1].copy()
                # Strictly causal baseline subtraction (uses only samples <= t=0)
                if paradigm == "p300" and s0 >= base_len:
                    base = np.mean(filtered[:, s0 - base_len : s0], axis=1, keepdims=True)
                    ep = ep - base
                all_epochs.append(ep)
                all_labels.append(active_code_to_label[ev_int])

    if not all_epochs:
        raise RuntimeError(f"Extracted 0 epochs for dataset '{dataset_id}' subject {subject_id}.")

    X = np.stack(all_epochs, axis=0).astype(np.float32)
    y = np.asarray(all_labels, dtype=np.int64)
    gate = CausalArtifactGate()
    art_scores = gate.score_batch(X)

    return SubjectEpochSet(
        dataset_id=dataset_id,
        paradigm=paradigm,
        subject_id=subject_id,
        X=X,
        y=y,
        sfreq=final_sfreq,
        channel_names=final_ch_names,
        class_names=class_names,
        artifact_scores=art_scores,
        causal=causal,
    )
