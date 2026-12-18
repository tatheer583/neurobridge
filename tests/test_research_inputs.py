"""Cache and decoder checks that never acquire EEG or train on the network."""

import mne
import numpy as np
import pytest

from eeg.data import bnci008
from eeg.data.registry import instantiate_moabb_dataset, load_registry
from paradigms import loaders


def test_nemar_cache_and_conflicting_duplicates(tmp_path):
    sourcedata = tmp_path / "NEMAR" / "nm000169" / "sourcedata"
    sourcedata.mkdir(parents=True)
    paths = [sourcedata / f"A{i:02}.mat" for i in range(1, 9)]
    for p in paths:
        p.write_bytes(p.name.encode())
    assert bnci008.cohort_files(tmp_path) == paths
    old = tmp_path / "008-2014"
    old.mkdir()
    (old / "A01.mat").write_bytes(paths[0].read_bytes())
    assert len(bnci008.cohort_files(tmp_path)) == 8
    (old / "A01.mat").write_bytes(b"different")
    with pytest.raises(ValueError, match="Conflicting.*A01"):
        bnci008.cohort_files(tmp_path)


@pytest.mark.parametrize("dataset", ["als_p300", "bnci2014_009_p300", "bi2013a", "openbmi_erp"])
def test_p300_event_codes_match_moabb(dataset):
    meta = load_registry()[dataset]
    assert meta.extra["event_markers"] == instantiate_moabb_dataset(meta).event_id


def test_annotation_codes_use_description_even_when_integers_collide(monkeypatch, tmp_path):
    # MNE assigns alphabetic annotation IDs. This dataset instead uses Target=1.
    from types import SimpleNamespace

    raw = mne.io.RawArray(
        np.zeros((2, 1024)), mne.create_info(["Fz", "Cz"], 256, "eeg"), first_samp=3000, verbose=False
    )
    raw.set_annotations(mne.Annotations([0.5, 1.5, 2.5], [0, 0, 0], ["Target", "NonTarget", "unrelated"]))
    ds = SimpleNamespace(
        event_id={"Target": 1, "NonTarget": 2}, get_data=lambda subjects: {1: {"0": {"0": raw}}}
    )
    monkeypatch.setattr(loaders, "instantiate_moabb_dataset", lambda meta: ds)
    monkeypatch.setattr(loaders, "get_data_dir", lambda create: tmp_path)
    monkeypatch.setattr(mne, "set_config", lambda *args, **kwargs: None)
    result = loaders.load_subject_epochs("openbmi_erp", 1)
    assert result.y.tolist() == [1, 0]


def test_conformer_forward_and_round_trip(tmp_path):
    from models.training.torch_trainer import TorchEEGDecoder, TrainConfig

    decoder = TorchEEGDecoder(22, 4, 375, sfreq=125, config=TrainConfig(arch="conformer"))
    x = np.random.default_rng(2).normal(size=(2, 22, 375))
    scores, _ = decoder.predict_logits(x)
    assert scores.shape == (2, 4) and np.isfinite(scores).all()
    path = tmp_path / "conformer.pt"
    decoder.save(path)
    restored = TorchEEGDecoder.load(path)
    np.testing.assert_allclose(restored.predict_logits(x)[0], scores)


def test_cross_subject_montage_must_match(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from models.training import run_benchmarks as runner

    def load(subject_id, **kwargs):
        names = ("Fz", "Cz") if subject_id == 1 else ("Cz", "Fz")
        return SimpleNamespace(channel_names=names, class_names=("a", "b"), sfreq=128, subject_id=subject_id)

    monkeypatch.setattr(runner, "get_data_dir", lambda create: tmp_path)
    monkeypatch.setattr(runner, "load_subject_epochs", load)
    subjects = runner._try_load_cached_subjects("als_p300", max_subjects=2)
    assert [s.subject_id for s in subjects] == [1]
