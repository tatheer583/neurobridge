"""Collect and inspect one complete checkerboard speller session from PhysioNet."""

import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import mne

from eeg.data.registry import get_data_dir

BASE = "https://physionet.org/files/bigp3bci/1.0.0/"


def inspect_session(fetch=False):
    root = get_data_dir() / "bigp3bci" / "1.0.0"
    manifest = Path(__file__).with_name("bigp3-session.sha256")
    for entry in manifest.read_text().splitlines():
        digest, name = entry.split()
        path = root / name
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
            try:
                with urlopen(BASE + name, timeout=90) as response, temp.open("wb") as out:
                    shutil.copyfileobj(response, out)
                verify(temp, digest)
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        verify(path, digest)
        if path.suffix == ".edf":
            with mne.io.read_raw_edf(path, preload=False, verbose="error") as raw:
                print(
                    f"{path.name}  {raw.n_times / raw.info['sfreq']:.1f} s  "
                    f"{raw.info['sfreq']:g} Hz  {len(raw.ch_names)} signals  "
                    f"{len(raw.annotations)} annotations"
                )


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {path}")
