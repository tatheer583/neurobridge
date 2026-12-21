# Datasets

**Raw EEG data is never committed to this repository.**
Large files (`.edf`, `.bdf`, `.set`, `.csv` exports, model weights) are ignored
by `.gitignore`. Store them locally, or use Git LFS / DVC if versioning is needed.

## Layout

- `metadata/` — JSON/YAML sidecars describing each recording or public dataset
  (subject ID, paradigm, sampling rate, montage, event markers, license, citation).

## Verified local collection

The Phase 4 check on 20 December 2026 found all **96 benchmark recordings** and **27 additional recordings**. The 123 unique files total 1,469,281,437 bytes. All SHA-256 digests matched, including available duplicate copies. SciPy opened all 45 MATLAB directories and MNE read all 30 FIF and 48 EDF headers. This verifies file identity and readability. Event timing and new model performance require separate analysis.

| Registry ID | Benchmark scope | Verified files including extras | Checksum source |
| --- | --- | ---: | --- |
| als_p300 | All 8 people, also used by EXP-03 and EXP-04 | 8 MAT | NEMAR nm000169 |
| bnci2014_009_p300 | First 5 people, 5 additional | 10 MAT | NEMAR nm000188 |
| bciciv_2a | All 9 people, training and evaluation | 18 MAT | NEMAR nm000139 |
| nakanishi2015_ssvep | All 9 distributed files | 9 MAT | NEMAR nm000118 |
| kalunga2016_ssvep | First 4 people, 8 additional | 30 FIF | NEMAR nm000123 |
| physionet_mi | First 6 people, runs 1, 2, 4, 6, 8, 10, 12, 14 | 48 EDF | [PhysioNet EEGMMIDB 1.0.0](https://physionet.org/files/eegmmidb/1.0.0/SHA256SUMS.txt) |

The [pinned inventory](../eeg/data/recordings.json) uses NEMAR sourcedata provenance and the PhysioNet release checksums. Additional files came from [BNCI 009](https://lampx.tugraz.at/~bci/database/009-2014/) and [Zenodo 2392979](https://zenodo.org/records/2392979). Check the Zenodo protocol exclusions before expanding a study. The benchmark splits are unchanged. Existing AAC text suites are in [aac_corpora.json](metadata/aac_corpora.json).

Run these checks from the project root with the research environment installed. They never request downloads, count each filename once across the two cache layouts and exit nonzero for missing or conflicting files.

```sh
uv run --no-sync neurobridge data verify
uv run --no-sync neurobridge data verify --expanded
```

To recreate the collection in an empty cache, first review each source's terms. The following commands use MOABB and need network access. Allow extra storage for cache copies.

```sh
uv run --no-sync neurobridge data download --multi-platform
uv run --no-sync neurobridge data download --dataset bnci2014_009_p300 --subjects 6-10
uv run --no-sync neurobridge data download --dataset kalunga2016_ssvep --subjects 5-12
```

The registry also lists candidate studies outside the active benchmark. OpenBMI, BI2013a, the Tsinghua collections, remaining PhysioNet participants and [bigP3BCI](https://physionet.org/content/bigp3bci/1.0.0/) recordings are outside this inventory. No participant video or personal messages are required to run the app or benchmarks. See [blink practice](../docs/phase-4.md) for separate optional model files and human validation gaps.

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
| `nakanishi2015_ssvep` | `moabb.datasets.Nakanishi2015` | 12-target JFPM SSVEP | 9 available | 1 | 8 EEG occipital | 256 Hz | Compact 8 ch occipital SSVEP starter benchmark |
| `tsinghua_bench` | `moabb.datasets.Wang2016` | 40-target JFPM SSVEP | 35 healthy | 1 (6 blocks) | 64 EEG | 250 Hz | High-ITR 40-symbol SSVEP communicator |
| `tsinghua_beta` | Liu et al. (2020) | 40-target QWERTY SSVEP | 70 healthy | 1 (4 blocks) | 64 EEG | 250 Hz | Realistic non-shielded SSVEP spelling |

## Reproducible Download CLI (`neurobridge-data`)

```bash
# List all registered datasets, sizes, and free cache disk space
uv run neurobridge-data list

# Starter suite (~1.28 GB before duplicate copies, including BNCI 009)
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
  "license": "NEMAR nm000169: CC-BY-NC-ND-4.0",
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

## Reproduce a checkerboard spelling session

The [bigP3BCI v1.0.0 release](https://physionet.org/content/bigp3bci/1.0.0/) by Mainsah, Fleeting, Balmat, Sellers and Collins is distributed under CC BY 4.0. The local starter collection contains every EDF from Study B, participant B_01, session SE001. Nine recordings occupy 57,994,150 bytes. The fetch command also downloads the authors’ README and license and verifies every file against pinned release checksums.

From a source checkout with the research environment installed:

~~~sh
uv run --no-sync neurobridge data bigp3 --fetch
uv run --no-sync neurobridge data bigp3
uv run --no-sync python -m experiments.bigp3_flash_baseline
~~~

The decoder fits shrinkage LDA on 4,500 flashes in six calibration runs. Inputs are the 16 EEG channels, averaged in ten bins over 625 ms after each flash and centered on the preceding 125 ms. On the three held-out runs, flash ROC AUC was 0.932, 0.911 and 0.898. Averaging the decoder scores over flashes containing each grid cell recovered 3/3, 4/4 and 3/3 prompted characters respectively. This offline result uses all repetitions and one participant in one session. Accuracy with new users, fewer repetitions and live timing requires separate evaluation.
