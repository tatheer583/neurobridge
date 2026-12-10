"""Environment, metadata registry, strict causality, and real-data smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eeg.data.registry import METADATA_DIR, get_data_dir, load_registry
from eeg.preprocessing.causal import CausalBandpassFilter, OnlineEuclideanAligner


def test_core_bci_stack_imports() -> None:
    """Verify all required BCI, signal, Riemannian, LSL, and DL libraries import cleanly."""
    import braindecode
    import mne
    import mne_lsl
    import moabb
    import pyriemann
    import scipy
    import sklearn
    import torch

    assert mne.__version__
    assert mne_lsl.__version__
    assert moabb.__version__
    assert pyriemann.__version__
    assert braindecode.__version__
    assert torch.__version__
    assert scipy.__version__
    assert sklearn.__version__


def test_dataset_metadata_registry_and_aac_corpora() -> None:
    """Ensure all registered dataset sidecars and EXP-02 text corpora load cleanly."""
    registry = load_registry()
    expected = {
        "als_p300",
        "bciciv_2a",
        "nakanishi2015_ssvep",
        "bi2013a",
        "openbmi_erp",
        "openbmi_ssvep",
        "openbmi_mi",
        "tsinghua_bench",
        "tsinghua_beta",
    }
    assert expected.issubset(set(registry.keys()))
    assert registry["als_p300"].moabb_class == "BNCI2014_008"
    assert registry["als_p300"].n_eeg_channels == 8

    corpora_path = METADATA_DIR / "aac_corpora.json"
    assert corpora_path.exists()
    corpora = json.loads(corpora_path.read_text(encoding="utf-8"))
    assert len(corpora["suite_a_in_distribution_aac"]) >= 10
    assert len(corpora["suite_b_oov_agency_stress"]) >= 10


def test_causal_bandpass_has_zero_future_leakage_and_chunk_equivalence() -> None:
    """Future perturbations must never affect past samples; chunked == continuous."""
    rng = np.random.default_rng(42)
    n_ch, n_samples, sfreq = 8, 1000, 250.0
    x_base = rng.standard_normal((n_ch, n_samples))
    x_future_perturbed = x_base.copy()
    x_future_perturbed[:, 600:] += 50.0  # large impulse strictly after sample 600

    f1 = CausalBandpassFilter(sfreq=sfreq, l_freq=0.5, h_freq=20.0, n_channels=n_ch, notch_freq=50.0)
    f2 = CausalBandpassFilter(sfreq=sfreq, l_freq=0.5, h_freq=20.0, n_channels=n_ch, notch_freq=50.0)
    y_base = f1.process(x_base)
    y_pert = f2.process(x_future_perturbed)

    # Strictly zero future leakage before sample 600
    np.testing.assert_array_equal(y_base[:, :600], y_pert[:, :600])

    # Chunk-by-chunk streaming must match continuous single-pass output
    f_chunked = CausalBandpassFilter(sfreq=sfreq, l_freq=0.5, h_freq=20.0, n_channels=n_ch, notch_freq=50.0)
    chunks = [f_chunked.process(x_base[:, i : i + 25]) for i in range(0, n_samples, 25)]
    y_chunked = np.concatenate(chunks, axis=1)
    np.testing.assert_allclose(y_chunked, y_base, rtol=1e-5, atol=1e-5)


def test_online_euclidean_aligner_causality_and_whitening() -> None:
    """OEA output at trial k must be invariant to trials > k and whiten covariance."""
    rng = np.random.default_rng(137)
    n_ch, n_times = 8, 200
    # Correlated spatial mixing matrix
    mixer = rng.standard_normal((n_ch, n_ch))
    trials = [mixer @ rng.standard_normal((n_ch, n_times)) for _ in range(30)]

    oea_a = OnlineEuclideanAligner(n_channels=n_ch, prior_weight=2.0)
    oea_b = OnlineEuclideanAligner(n_channels=n_ch, prior_weight=2.0)

    out_a = [oea_a.transform_and_update(t) for t in trials]
    trials_future_changed = trials[:15] + [t * 25.0 for t in trials[15:]]
    out_b = [oea_b.transform_and_update(t) for t in trials_future_changed]

    for k in range(15):
        np.testing.assert_array_equal(out_a[k], out_b[k])

    # Late aligned trials should have near-identity spatial covariance
    late_covs = [np.cov(ep) for ep in out_a[-10:]]
    mean_cov = np.mean(late_covs, axis=0)
    off_diag = mean_cov - np.diag(np.diag(mean_cov))
    assert np.linalg.norm(off_diag) < np.linalg.norm(mixer @ mixer.T - np.diag(np.diag(mixer @ mixer.T)))


def test_cached_als_p300_real_data_pipeline_if_present() -> None:
    """Run an end-to-end causal filter + OEA + pyRiemann/EEGNet smoke test on real ALS EEG."""
    data_dir = get_data_dir(create=False)
    if not data_dir.exists() or not any(Path(data_dir).rglob("*")):
        pytest.skip("No downloaded EEG datasets found yet in NEUROBRIDGE_DATA_DIR.")

    import mne
    import torch
    from braindecode.models import EEGNet
    from moabb.datasets import BNCI2014_008
    from pyriemann.estimation import Covariances

    mne.set_config("MNE_DATA", str(data_dir), set_env=True)
    ds = BNCI2014_008()
    raw = ds.get_data(subjects=[1])[1]["0"]["0"]
    sfreq = float(raw.info["sfreq"])
    eeg_picks = mne.pick_types(raw.info, eeg=True)
    data = raw.get_data(picks=eeg_picks)[:, : int(sfreq * 10)]  # first 10 seconds

    filt = CausalBandpassFilter(sfreq=sfreq, l_freq=0.5, h_freq=20.0, n_channels=len(eeg_picks))
    filtered = filt.process(data)
    assert filtered.shape == data.shape

    # Split into 10 one-second epochs and run causal OEA + pyRiemann + EEGNet forward pass
    n_t = int(sfreq)
    epochs = [filtered[:, i * n_t : (i + 1) * n_t] for i in range(10)]
    oea = OnlineEuclideanAligner(n_channels=len(eeg_picks))
    aligned = np.stack([oea.transform_and_update(ep) for ep in epochs], axis=0)

    covs = Covariances(estimator="oas").fit_transform(aligned.astype(np.float64))
    assert covs.shape == (10, len(eeg_picks), len(eeg_picks))

    model = EEGNet(
        n_chans=len(eeg_picks),
        n_outputs=2,
        n_times=n_t,
        final_layer_with_constraint=True,
    )
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(aligned))
    assert logits.shape == (10, 2)
