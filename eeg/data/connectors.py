"""Unified multi-platform EEG dataset & open-weights connectors.

Bridges MOABB (NEMAR / BNCI / PhysioNet / Zenodo / GigaDB), OpenNeuro BIDS (`mne-bids`),
Hugging Face Hub (EEG foundation models & parquet/tensor datasets), and local Kaggle/EDF/GDF/FIF
recordings into standard MNE `Raw` objects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mne

from eeg.data.registry import get_data_dir, instantiate_moabb_dataset, load_registry


def load_moabb_subject_runs(dataset_id: str, subject: int) -> dict[str, dict[str, mne.io.BaseRaw]]:
    """Load a subject's sessions/runs via MOABB using NeuroBridge's configured data cache."""
    data_dir = get_data_dir(create=True)
    mne.set_config("MNE_DATA", str(data_dir), set_env=True)
    registry = load_registry()
    if dataset_id not in registry:
        raise KeyError(f"Unknown dataset_id '{dataset_id}'.")
    ds = instantiate_moabb_dataset(registry[dataset_id])
    return ds.get_data(subjects=[subject])[subject]


def load_bids_subject(
    bids_root: str | Path,
    subject: str,
    task: str,
    session: str | None = None,
    run: str | None = None,
) -> mne.io.BaseRaw:
    """Load an OpenNeuro / NEMAR BIDS-formatted EEG recording via ``mne-bids``."""
    from mne_bids import BIDSPath, read_raw_bids

    bids_path = BIDSPath(
        root=Path(bids_root),
        subject=subject,
        task=task,
        session=session,
        run=run,
        datatype="eeg",
    )
    return read_raw_bids(bids_path, verbose="ERROR")


def load_local_eeg_file(
    file_path: str | Path,
    sfreq: float | None = None,
    ch_names: list[str] | None = None,
) -> mne.io.BaseRaw:
    """Load a local EEG recording (EDF, BDF, GDF, FIF, BrainVision, EEGLAB .set, or Kaggle CSV)."""
    path = Path(file_path)
    ext = path.suffix.lower()
    if ext == ".edf":
        return mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if ext == ".bdf":
        return mne.io.read_raw_bdf(path, preload=True, verbose="ERROR")
    if ext == ".gdf":
        return mne.io.read_raw_gdf(path, preload=True, verbose="ERROR")
    if ext == ".fif":
        return mne.io.read_raw_fif(path, preload=True, verbose="ERROR")
    if ext == ".vhdr":
        return mne.io.read_raw_brainvision(path, preload=True, verbose="ERROR")
    if ext == ".set":
        return mne.io.read_raw_eeglab(path, preload=True, verbose="ERROR")
    if ext == ".csv":
        import pandas as pd

        if sfreq is None:
            raise ValueError("`sfreq` must be provided when loading tabular Kaggle/CSV EEG files.")
        df = pd.read_csv(path)
        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        selected = ch_names if ch_names else numeric_cols
        data = df[selected].to_numpy(dtype=float).T
        info = mne.create_info(ch_names=selected, sfreq=sfreq, ch_types="eeg")
        return mne.io.RawArray(data, info, verbose="ERROR")
    raise ValueError(f"Unsupported EEG file extension '{ext}' for {path}.")


def load_hf_eeg_foundation_model(
    model_key: str,
    n_chans: int,
    n_outputs: int,
    n_times: int,
    pretrained: bool = False,
) -> Any:
    """Instantiate a Braindecode EEG foundation model (`labram`, `cbramod`, `eegpt`, `biot`).

    When ``pretrained=True``, pulls open weights from Hugging Face Hub (`braindecode/*-pretrained`)
    into the local cache.
    """
    import braindecode.models as bm

    key = model_key.lower()
    repo_map = {
        "labram": ("Labram", "braindecode/labram-pretrained"),
        "cbramod": ("CBraMod", "braindecode/cbramod-pretrained"),
        "eegpt": ("EEGPT", "braindecode/eegpt-pretrained"),
        "biot": ("BIOT", None),
    }
    if key not in repo_map:
        raise ValueError(f"Unknown foundation model '{model_key}'. Choose from {list(repo_map)}.")

    cls_name, repo_id = repo_map[key]
    model_cls = getattr(bm, cls_name)
    if pretrained and repo_id is not None and hasattr(model_cls, "from_pretrained"):
        return model_cls.from_pretrained(
            repo_id,
            n_chans=n_chans,
            n_outputs=n_outputs,
            n_times=n_times,
        )
    return model_cls(n_chans=n_chans, n_outputs=n_outputs, n_times=n_times)
