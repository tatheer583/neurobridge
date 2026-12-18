# Datasets

**Raw EEG data is never committed to this repository.**
Large files (`.edf`, `.bdf`, `.set`, `.csv` exports, model weights) are ignored
by `.gitignore`. Store them locally, or use Git LFS / DVC if versioning is needed.

## Layout

- `metadata/` — JSON/YAML sidecars describing each recording or public dataset
  (subject ID, paradigm, sampling rate, montage, event markers, license, citation).

## Naming Convention

`<paradigm>_<subject>_<session>_<date>`
example: `p300_S01_sess01_2026-11-18`

## Curated Public Dataset Registry (Phases 1–5)

NeuroBridge starts with reproducible public datasets streamed locally via `MOABB` / `MNE-LSL` (`PlayerRaw`) before live hardware acquisition:

| Registry ID | MOABB / Source Loader | Paradigm | Subjects | Sessions | Channels | Native Fs | Role in NeuroBridge |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `openbmi_erp` | `moabb.datasets.Lee2019_ERP` | P300 $6\times 6$ Face Speller | 54 healthy | 2 | 62 EEG (+4 EMG) | 1000 Hz | Primary cross-subject P300 & 62→8 ch ablation |
| `openbmi_ssvep` | `moabb.datasets.Lee2019_SSVEP` | 4-target SSVEP | 54 healthy | 2 | 62 EEG (+4 EMG) | 1000 Hz | Same 54 subjects — cross-paradigm comparison |
| `openbmi_mi` | `moabb.datasets.Lee2019_MI` | 2-class Motor Imagery | 54 healthy | 2 | 62 EEG (+4 EMG) | 1000 Hz | BCI-inefficiency & cross-session transfer stress test |
| `als_p300` | `moabb.datasets.BNCI2014_008` | Clinical P300 $6\times 6$ | 8 ALS | 1 | 8 EEG | 256 Hz | Clinical healthy-to-ALS low-channel transfer (`H4`) |
| `bi2013a` | `moabb.datasets.BI2013a` | Adaptive P300 ERP | 24 healthy | Up to 8 | 16 EEG | 512 Hz | Multi-session longitudinal drift (`OTTA`) |
| `bciciv_2a` | `moabb.datasets.BNCI2014_001` | 4-class Motor Imagery | 9 healthy | 2 | 22 EEG (+3 EOG) | 250 Hz | Classic MI literature benchmark anchor |
| `nakanishi2015_ssvep` | `moabb.datasets.Nakanishi2015` | 12-target JFPM SSVEP | 10 healthy | 1 | 8 EEG occipital | 256 Hz | Compact 8 ch occipital SSVEP starter benchmark |
| `tsinghua_bench` | `moabb.datasets.Wang2016` | 40-target JFPM SSVEP | 35 healthy | 1 (6 blocks) | 64 EEG | 250 Hz | High-ITR 40-symbol SSVEP communicator |
| `tsinghua_beta` | Liu et al. (2020) | 40-target QWERTY SSVEP | 70 healthy | 1 (4 blocks) | 64 EEG | 250 Hz | Realistic non-shielded SSVEP spelling |

## Reproducible Download CLI (`neurobridge-data`)

```bash
# List all registered datasets, sizes, and free cache disk space
uv run neurobridge-data list

# Download compact starter suite (~500 MB: als_p300, bciciv_2a, nakanishi2015_ssvep)
uv run neurobridge-data download --starter

# Download a subject subset of a large cohort (e.g., OpenBMI)
uv run neurobridge-data download --dataset openbmi_erp --subjects 1-3

# Verify channels, sampling rate, and duration of a cached subject
uv run neurobridge-data inspect --dataset als_p300 --subject 1
```

> Full dataset audit, preprocessing rules, and leakage safeguards are documented in [`research/literature-review/03-datasets-benchmarks-and-evaluation.md`](../research/literature-review/03-datasets-benchmarks-and-evaluation.md).

## Metadata Sidecar Schema (`metadata/<dataset_id>.json`)

```json
{
  "dataset_id": "als_p300",
  "moabb_class": "BNCI2014_008",
  "paradigm": "p300",
  "population": "clinical_als",
  "n_subjects": 8,
  "n_sessions": 1,
  "sampling_rate_hz": 256,
  "mains_freq_hz": 50,
  "channels": ["Fz", "Cz", "Pz", "Oz", "P3", "P4", "PO7", "PO8"],
  "reference": "linked_earlobes",
  "event_markers": {"Target": 2, "NonTarget": 1},
  "citation": "Riccio et al., Frontiers in Human Neuroscience, 2013 (doi:10.3389/fnhum.2013.00732)",
  "license": "CC-BY / BNCI Horizon 2020 Open Access",
  "local_raw_path": "datasets/raw/bnci2014_008/"
}
```

For MOABB P300 datasets, `event_markers` records the codes exposed by the
MOABB adapter. Native files can use different codes. The epoch loader maps
NonTarget to class 0 and Target to class 1. The BNCI 008 native replay reader
checks its own class and flash ordering separately.

## Adding a Dataset

1. Place raw files in a local (git-ignored) folder (`datasets/raw/`).
2. Create a metadata sidecar in `metadata/` following the schema above.
3. Document provenance: public dataset name + DOI/license, or your IRB-approved collection protocol.
