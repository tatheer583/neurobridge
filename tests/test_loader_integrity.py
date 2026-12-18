"""Loader regressions use local MNE arrays and tiny MATLAB fixtures."""

import mne
import numpy as np
import pytest
from scipy.io import savemat

from eeg.io import load_bci_competition_iii
from eeg.preprocessing.rate import CausalResampler
from models.training import run_pipeline
from paradigms.loaders import _filter_raw_data


def filter_raw(values, channels=None, target=128):
    raw = mne.io.RawArray(values, mne.create_info(["Fz", "Pz"], 256, "eeg"), verbose=False)
    return _filter_raw_data(raw, 0.5, 20, None, True, target, channels)


def test_causal_rate_conversion_and_units_ignore_future():
    x = np.random.default_rng(1).normal(0, 1e-6, (2, 2048))
    y = x.copy()
    y[:, 1024:] += 0.001
    baseline, rate, _ = filter_raw(x)
    assert baseline.shape == (2, 1024) and rate == 128
    np.testing.assert_array_equal(filter_raw(y)[0][:, :512], baseline[:, :512])
    # A changing overall median must never change the conversion of volts.
    y[:, 700:] += 0.1
    np.testing.assert_array_equal(
        filter_raw(y, target=None)[0][:, :700], filter_raw(x, target=None)[0][:, :700]
    )


@pytest.mark.parametrize("requested", [["Fz", "Cz"], ["Fz", "FZ"], []])
def test_bad_montage_fails_closed(requested):
    with pytest.raises(ValueError, match="channel"):
        filter_raw(np.zeros((2, 600)), requested)


def test_montage_keeps_requested_order():
    _, _, names = filter_raw(np.zeros((2, 600)), ["pz", "FZ"])
    assert names == ("Pz", "Fz")


@pytest.mark.parametrize("rates", [(256, 128), (250, 125), (250, 128), (128, 250)])
def test_resampling_keeps_filter_state_and_clock(rates):
    from scipy.signal import upfirdn

    x = np.random.default_rng(42).normal(size=(2, 1007))
    converter = CausalResampler(*rates, 2)
    out = []
    for block in np.split(x, [1, 2, 20, 20, 83, 421, 997], axis=1):
        out.append(converter.process(block))
    count = int(np.ceil(x.shape[1] * rates[1] / rates[0]))
    expected = upfirdn(converter.taps, x, up=converter.up, down=converter.down)[:, :count]
    np.testing.assert_allclose(np.concatenate(out, axis=1), expected, atol=1e-12)


def test_downsampling_suppresses_alias_and_keeps_passband():
    t = np.arange(4096) / 256
    x = np.sin(2 * np.pi * np.array([[10], [100]]) * t)
    y = CausalResampler(256, 128, 2).process(x)
    assert np.max(np.abs(y[0, 100:])) > 0.95
    assert np.max(np.abs(y[1, 100:])) < 0.01


def make_mat(path, *, transposed=False, labels="AB"):
    count = len(labels) if labels else 1
    signal = np.arange(count * 600 * 8).reshape(count, 600, 8)
    markers = np.zeros((count, 600))
    markers[:, 30:36] = 1
    data = dict(
        Signal=signal.transpose(0, 2, 1) if transposed else signal, Flashing=markers, StimulusCode=markers
    )
    if labels:
        data["TargetChar"] = labels
    savemat(path, data)
    return signal


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("labels", ["AB", "A"])
def test_bci3_matlab_layouts(tmp_path, transposed, labels):
    path = tmp_path / "bci.mat"
    signal = make_mat(path, transposed=transposed, labels=labels)
    rec = load_bci_competition_iii(path)
    np.testing.assert_array_equal(rec["epochs"], signal[:, 30:222].transpose(0, 2, 1))
    assert rec["char_labels"].tolist() == list(labels)
    assert rec["target"].tolist() == [True, False][: len(labels)]


def test_no_ground_truth_is_not_a_negative_label(tmp_path):
    path = tmp_path / "test.mat"
    make_mat(path, labels=None)
    rec = load_bci_competition_iii(path)
    assert rec["epochs"].shape == (1, 8, 192)
    assert rec["target"] is None
    with pytest.raises(ValueError, match="ground truth"):
        run_pipeline(rec, rec)


def test_bci3_ambiguous_signal_axes(tmp_path):
    path = tmp_path / "ambiguous.mat"
    savemat(path, dict(Signal=np.zeros((1, 8, 8)), Flashing=np.ones((1, 8)), StimulusCode=np.ones((1, 8))))
    with pytest.raises(ValueError, match="sample axis"):
        load_bci_competition_iii(path)
