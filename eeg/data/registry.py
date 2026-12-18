"""Dataset metadata loader and storage-path resolver for NeuroBridge."""

from __future__ import annotations

import json
import os
import re
from importlib.resources import files
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
_BUNDLE = Path(str(files("eeg").joinpath("_assets")))
_INSTALLED = _BUNDLE.is_dir()
REFERENCE_ROOT = _BUNDLE if _INSTALLED else REPO_ROOT
WORK_ROOT = Path.home() / ".neurobridge" if _INSTALLED else REPO_ROOT
METADATA_DIR = REFERENCE_ROOT / "datasets" / "metadata"


def benchmark_root() -> Path:
    """Use the frozen studies unless a specific completed local run was selected."""
    run_id = os.environ.get("NEUROBRIDGE_RUN_ID")
    if not run_id:
        return REFERENCE_ROOT / "experiments"
    if not re.fullmatch(r"[0-9]{8}T[0-9]{12}Z", run_id):
        raise ValueError("Invalid NeuroBridge run ID")
    runs = (WORK_ROOT / "experiments" / "runs").resolve()
    run = (runs / run_id).resolve()
    if run.parent != runs or not (run / "manifest.json").is_file():
        raise ValueError("No complete benchmark run for the selected ID")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("run_id") != run_id or manifest.get("source") != "offline_research":
        raise ValueError("Unexpected benchmark manifest")
    return run


class DatasetMetadata(BaseModel):
    """Typed metadata sidecar loaded from ``datasets/metadata/<id>.json``."""

    dataset_id: str
    name: str
    platform: str = "MOABB / Open Access"
    moabb_class: str | None = None
    paradigm: str
    population: str = "healthy"
    n_subjects: int
    n_sessions: int = 1
    sampling_rate_hz: int
    mains_freq_hz: int = 50
    n_eeg_channels: int
    estimated_size_mb: int = 0
    starter_recommended: bool = False
    citation: str = ""
    doi: str = ""
    license: str = ""
    role: str = ""
    storage_note: str = ""
    source_url: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def get_data_dir(create: bool = True) -> Path:
    """Resolve the local raw EEG cache directory from ``.env`` / ``NEUROBRIDGE_DATA_DIR``.

    Also exports ``MNE_DATA`` so MOABB/MNE caches stay strictly inside this folder.
    """
    load_dotenv(WORK_ROOT / ".env", override=False)
    raw_setting = os.environ.get("NEUROBRIDGE_DATA_DIR", "./datasets/raw")
    data_path = Path(raw_setting)
    if not data_path.is_absolute():
        data_path = (WORK_ROOT / data_path).resolve()
    if create:
        data_path.mkdir(parents=True, exist_ok=True)
    os.environ["MNE_DATA"] = str(data_path)
    return data_path


def load_registry() -> dict[str, DatasetMetadata]:
    """Load all dataset sidecars from ``datasets/metadata/*.json``."""
    registry: dict[str, DatasetMetadata] = {}
    if not METADATA_DIR.exists():
        return registry

    known_fields = set(DatasetMetadata.model_fields.keys())
    for json_file in sorted(METADATA_DIR.glob("*.json")):
        payload = json.loads(json_file.read_text(encoding="utf-8"))
        if "dataset_id" not in payload:
            continue
        extra = {k: v for k, v in payload.items() if k not in known_fields}
        base = {k: v for k, v in payload.items() if k in known_fields}
        meta = DatasetMetadata(**base, extra=extra)
        registry[meta.dataset_id] = meta
    return registry


def load_platform_ecosystem() -> dict[str, Any]:
    """Load the external platform ecosystem metadata (Hugging Face, OpenNeuro, Kaggle)."""
    eco_path = METADATA_DIR / "platform_ecosystem.json"
    if not eco_path.exists():
        return {}
    return json.loads(eco_path.read_text(encoding="utf-8"))


def instantiate_moabb_dataset(meta: DatasetMetadata) -> Any:
    """Dynamically instantiate the MOABB dataset class listed in metadata."""
    if not meta.moabb_class:
        raise ValueError(
            f"Dataset '{meta.dataset_id}' has no automatic MOABB loader. "
            f"Manual source: {meta.source_url or 'see metadata JSON'}"
        )
    import moabb.datasets as moabb_datasets

    cls = getattr(moabb_datasets, meta.moabb_class, None)
    if cls is None:
        raise AttributeError(f"MOABB dataset class '{meta.moabb_class}' was not found in moabb.datasets.")
    return cls()
