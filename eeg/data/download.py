"""CLI utility to inspect and download public EEG datasets across open platforms."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from eeg.data.registry import (
    get_data_dir,
    instantiate_moabb_dataset,
    load_platform_ecosystem,
    load_registry,
)

app = typer.Typer(
    name="neurobridge-data",
    help="Manage multi-platform public EEG datasets (NEMAR, BNCI, PhysioNet, Zenodo, GigaDB, HF).",
    no_args_is_help=True,
)
console = Console()

# Curated multi-platform collection plan spanning 5 distinct public neuroscience platforms
# while staying safely under ~1.8 GB total on local disk.
MULTI_PLATFORM_CURATED: list[tuple[str, str | None]] = [
    ("als_p300", None),  # NEMAR / BNCI Horizon 2020 (8 ALS subjects)
    ("bnci2014_009_p300", "1-5"),  # NEMAR / BNCI Horizon 2020 (5 healthy P300 subjects)
    ("bciciv_2a", None),  # NEMAR / BCI Competition IV (9 MI subjects)
    ("nakanishi2015_ssvep", None),  # NEMAR / UCSD GitHub (9 SSVEP subjects)
    ("physionet_mi", "1-6"),  # PhysioNet MIT EEGMMIDB (6 subjects, 64 ch)
    ("kalunga2016_ssvep", "1-4"),  # Zenodo / UVSQ (4 subjects, 8 ch SSVEP)
]


def audit_cache(root: Path, plan: dict, expanded: bool) -> dict:
    """Count each recording once and check every present copy against the pinned digest."""
    results = {}
    for dataset, spec in plan.items():
        expected = dict(spec["files"])
        if expanded:
            expected.update(spec["additional"])
        row = {"expected": len(expected), "verified": 0, "bytes": 0, "missing": [], "invalid": []}
        for name, digest in expected.items():
            copies = [root / folder / name for folder in spec["roots"]]
            found = [p for p in copies if p.is_file()]
            if not found:
                row["missing"].append(name)
                continue
            valid = True
            for path in found:
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                        row["invalid"].append(path.relative_to(root).as_posix())
                        valid = False
            if valid:
                row["verified"] += 1
                row["bytes"] += found[0].stat().st_size
        results[dataset] = row
    return results


@app.command("bigp3")
def bigp3(
    fetch: bool = typer.Option(False, "--fetch", help="Download missing files from PhysioNet."),
) -> None:
    """Verify and inspect the Study B starter session. Use --fetch for first setup."""
    from eeg.data.bigp3 import inspect_session

    try:
        inspect_session(fetch)
    except FileNotFoundError as error:
        raise typer.BadParameter("Session incomplete. Run data bigp3 --fetch.") from error


@app.command("verify")
def verify_cache(
    expanded: bool = typer.Option(False, "--expanded", help="Include all BNCI 009 and Kalunga runs."),
) -> None:
    """Verify the six benchmark inputs offline. Print JSON and exit nonzero for any gaps."""
    plan = json.loads(Path(__file__).with_name("recordings.json").read_text(encoding="utf-8"))
    report = audit_cache(get_data_dir(create=False), plan, expanded)
    typer.echo(json.dumps(report, indent=2))
    if any(row["expected"] != row["verified"] for row in report.values()):
        raise typer.Exit(code=1)


def _parse_subjects(subjects_str: str | None, valid_subjects: list[int]) -> list[int]:
    if not subjects_str:
        return list(valid_subjects)
    requested: list[int] = []
    for token in subjects_str.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            requested.extend(range(int(start_s), int(end_s) + 1))
        else:
            requested.append(int(token))
    valid_set = set(valid_subjects)
    filtered = sorted(s for s in set(requested) if s in valid_set)
    if not filtered:
        raise ValueError(
            f"None of requested subjects {requested} exist in dataset subject_list {valid_subjects}."
        )
    return filtered


def _free_gb(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


@app.command("list")
def list_datasets() -> None:
    """Display all multi-platform datasets registered in datasets/metadata/."""
    data_dir = get_data_dir(create=True)
    registry = load_registry()
    table = Table(title=f"NeuroBridge Multi-Platform Dataset Registry (Cache: {data_dir})")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Platform", style="blue")
    table.add_column("Paradigm", style="magenta")
    table.add_column("Subj", justify="right")
    table.add_column("Ch", justify="right")
    table.add_column("Fs", justify="right")
    table.add_column("Est. MB", justify="right")

    for ds_id, meta in registry.items():
        table.add_row(
            ds_id,
            meta.platform,
            meta.paradigm,
            str(meta.n_subjects),
            str(meta.n_eeg_channels),
            str(meta.sampling_rate_hz),
            str(meta.estimated_size_mb),
        )
    console.print(table)

    eco = load_platform_ecosystem()
    fms = eco.get("pretrained_eeg_foundation_models", [])
    if fms:
        fm_names = ", ".join(f"{m['model_id']} ({m['repo_id']})" for m in fms)
        console.print(f"[bold green]Hugging Face EEG-FMs:[/bold green] {fm_names}")
    console.print(f"[dim]Free disk space at cache path: {_free_gb(data_dir):.2f} GB[/dim]")


@app.command("download")
def download_dataset(
    dataset: str | None = typer.Option(
        None, "--dataset", "-d", help="Dataset ID from `neurobridge-data list`."
    ),
    starter: bool = typer.Option(
        False,
        "--starter",
        help="Download compact starter suite across P300, MI, and SSVEP.",
    ),
    multi_platform: bool = typer.Option(
        False,
        "--multi-platform",
        help="Collect curated real EEG datasets from 5 platforms (NEMAR, BNCI, PhysioNet, Zenodo, UCSD).",
    ),
    subjects: str | None = typer.Option(
        None,
        "--subjects",
        "-s",
        help="Optional subject subset, e.g. '1,2,3' or '1-5' (recommended for OpenBMI/PhysioNet).",
    ),
    force_large: bool = typer.Option(
        False,
        "--force-large",
        help="Allow downloading datasets estimated over 2 GB without subject subsetting.",
    ),
) -> None:
    """Download one dataset, starter suite, or curated multi-platform collection."""
    data_dir = get_data_dir(create=True)
    registry = load_registry()

    plan: list[tuple[str, str | None]] = []
    if multi_platform:
        plan = list(MULTI_PLATFORM_CURATED)
    elif starter:
        plan = [(ds_id, subjects) for ds_id, m in registry.items() if m.starter_recommended]
    elif dataset:
        if dataset not in registry:
            console.print(f"[red]Unknown dataset '{dataset}'. Run `neurobridge-data list`.[/red]")
            raise typer.Exit(code=1)
        if dataset == "bigp3bci_physionet":
            if subjects and subjects.strip() not in {"1", "1-1"}:
                raise typer.BadParameter("Only B_01 is available in this subset")
            bigp3(fetch=True)
            return
        plan = [(dataset, subjects)]
    else:
        console.print("[red]Specify --dataset <id>, --starter, or --multi-platform.[/red]")
        raise typer.Exit(code=1)

    import mne

    mne.set_config("MNE_DATA", str(data_dir), set_env=True)

    for ds_id, subj_spec in plan:
        meta = registry[ds_id]
        ds = instantiate_moabb_dataset(meta)
        subj_list = _parse_subjects(subj_spec, list(ds.subject_list))
        est_mb = meta.estimated_size_mb * (len(subj_list) / max(len(ds.subject_list), 1))
        free_mb = _free_gb(data_dir) * 1024

        if est_mb > 2500 and not force_large:
            console.print(
                f"[yellow]Safety guard:[/yellow] '{ds_id}' for {len(subj_list)} subjects is "
                f"~{est_mb / 1024:.1f} GB (free: {free_mb / 1024:.1f} GB). "
                "Pass `--subjects 1-3` or `--force-large`, or point NEUROBRIDGE_DATA_DIR to a larger drive."
            )
            raise typer.Exit(code=2)

        if est_mb * 1.4 > free_mb:
            console.print(
                f"[red]Insufficient disk space[/red] at {data_dir} "
                f"(need ~{est_mb / 1024:.2f} GB, free {free_mb / 1024:.2f} GB)."
            )
            raise typer.Exit(code=2)

        console.print(
            f"[bold cyan][{meta.platform}][/bold cyan] Downloading [bold]{ds_id}[/bold] "
            f"({meta.moabb_class}, subjects={subj_list}) -> {data_dir}"
        )
        ds.download(subject_list=subj_list, path=str(data_dir), accept=True)
        console.print(f"[green]Completed {ds_id}[/green] ({len(subj_list)} subjects).")


@app.command("inspect")
def inspect_dataset(
    dataset: str = typer.Option(..., "--dataset", "-d", help="Dataset ID to inspect."),
    subject: int = typer.Option(1, "--subject", "-s", help="Subject ID."),
) -> None:
    """Load one cached subject with MOABB/MNE and verify channels, Fs, and duration."""
    data_dir = get_data_dir(create=True)
    registry = load_registry()
    if dataset not in registry:
        console.print(f"[red]Unknown dataset '{dataset}'.[/red]")
        raise typer.Exit(code=1)

    import mne

    mne.set_config("MNE_DATA", str(data_dir), set_env=True)
    meta = registry[dataset]
    if dataset == "bigp3bci_physionet":
        if subject != 1:
            raise typer.BadParameter("Only B_01 is available in this subset")
        bigp3(fetch=False)
        return
    ds = instantiate_moabb_dataset(meta)
    sessions = ds.get_data(subjects=[subject])[subject]

    console.print(f"[bold]{meta.name}[/bold] [{meta.platform}] — Subject {subject}")
    for sess_name, runs in sessions.items():
        for run_name, raw in runs.items():
            duration_s = raw.n_times / raw.info["sfreq"]
            eeg_picks = mne.pick_types(raw.info, eeg=True)
            console.print(
                f"  • {sess_name}/{run_name}: "
                f"{len(eeg_picks)} EEG ch ({len(raw.ch_names)} total), "
                f"Fs={raw.info['sfreq']:.1f} Hz, duration={duration_s:.1f}s"
            )


if __name__ == "__main__":
    app()
