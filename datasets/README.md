# Datasets

**Raw EEG data is never committed to this repository.**
Large files (`.edf`, `.bdf`, `.set`, `.csv` exports, model weights) are ignored
by `.gitignore`. Store them locally, or use Git LFS / DVC if versioning is needed.

## Layout

- `metadata/` — JSON/YAML sidecars describing each recording
  (subject ID, paradigm, sampling rate, montage, event markers, license).

## Naming Convention

`<paradigm>_<subject>_<session>_<date>`
example: `p300_S01_sess01_2026-11-18`

## Adding a Dataset

1. Place raw files in a local (git-ignored) folder.
2. Create a metadata sidecar in `metadata/`.
3. Document provenance: public dataset name + license, or your collection protocol.
