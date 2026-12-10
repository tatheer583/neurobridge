"""Dataset metadata loader and storage-path resolver for NeuroBridge."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
METADATA_DIR = REPO_ROOT / "datasets" / "metadata"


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
    load_dotenv(REPO_ROOT / ".env", override=False)
    raw_setting = os.environ.get("NEUROBRIDGE_DATA_DIR", "./datasets/raw")
    data_path = Path(raw_setting)
    if not data_path.is_absolute():
        data_path = (REPO_ROOT / data_path).resolve()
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
