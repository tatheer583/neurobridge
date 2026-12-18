"""Unified NeuroBridge modern CLI (`neurobridge data | train | serve | status`)."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.panel import Panel

from communicator.backend.local import LOCAL_HOSTS
from eeg.data.download import app as data_app
from eeg.data.registry import REFERENCE_ROOT, WORK_ROOT, benchmark_root, get_data_dir, load_registry

app = typer.Typer(
    name="neurobridge",
    help="NeuroBridge — local communication workspace and separate EEG research tools.",
    no_args_is_help=True,
)
app.add_typer(data_app, name="data", help="List, download, and inspect multi-platform EEG datasets.")
console = Console()


@app.command("assist")
def assist(
    port: int = typer.Option(8010, "--port", "-p", min=1, max=65535, help="Local port."),
) -> None:
    """Open a local-only English and Urdu communication workspace."""
    import uvicorn

    typer.echo(f"Open http://127.0.0.1:{port}/communicate")
    uvicorn.run(
        "communicator.assist.app:app",
        host="127.0.0.1",
        port=port,
        proxy_headers=False,
        access_log=False,
    )


@app.command("status")
def status() -> None:
    """Display environment health, cached datasets, trained checkpoints, and benchmark artifacts."""
    data_dir = get_data_dir(create=False)
    reg = load_registry()
    root = benchmark_root()
    checkpoint_root = WORK_ROOT / "models" if root == REFERENCE_ROOT / "experiments" else root
    ckpts = list((checkpoint_root / "checkpoints").glob("*"))
    results = list((root / "results").glob("*.csv"))
    figs = list((root / "reports" / "figures").glob("*.png"))

    summary = (
        f"[bold cyan]Working directory:[/bold cyan] {WORK_ROOT}\n"
        f"[bold cyan]Raw Data Cache:[/bold cyan] {data_dir}\n"
        f"[bold cyan]Registered Datasets:[/bold cyan] {len(reg)} across NEMAR, BNCI, PhysioNet, Zenodo, GigaDB, Tsinghua, HF\n"
        f"[bold cyan]Trained Checkpoints:[/bold cyan] {len(ckpts)} files\n"
        f"[bold cyan]Benchmarks:[/bold cyan] {root} ({len(results)} CSVs, {len(figs)} figures)"
    )
    console.print(Panel(summary, title="NeuroBridge Platform Status", border_style="blue"))


@app.command("train")
def train_benchmarks(
    epochs: int = typer.Option(12, "--epochs", "-e", help="Training epochs for PyTorch EEG models."),
) -> None:
    """Train and evaluate Riemannian, FBCCA, and PyTorch models across all cached datasets."""
    from models.training.run_benchmarks import run_all_benchmarks

    run_all_benchmarks(epochs_dl=epochs)


@app.command("serve")
def serve_dashboard(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port."),
) -> None:
    """Launch the local research simulator and offline study dashboard."""
    if host not in LOCAL_HOSTS:
        raise typer.BadParameter("The research simulator accepts loopback hosts only")
    import uvicorn

    console.print(f"[bold green]Launching NeuroBridge Dashboard[/bold green] at http://{host}:{port}")
    uvicorn.run("communicator.backend.server:app", host=host, port=port, reload=False, proxy_headers=False)


@app.command("personalize")
def personalize(output: str = typer.Option("", help="Create a new aggregate CSV file")):
    """Compare personal calibration with population LDA on the same later selections."""
    from eeg.data.bnci008 import cohort_files, read_recording
    from models.evaluation.personalization import comparison

    try:
        result = comparison([read_recording(p) for p in cohort_files(get_data_dir(create=False))])
        if output:
            result.to_csv(output, index=False, float_format="%.6f", mode="x")
        typer.echo(result.to_string(index=False))
    except (OSError, ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("replay")
def replay(output: str = typer.Option("", help="Create a new aggregate CSV file")):
    """Run EXP-03 on eight local BNCI 008 recordings. No downloads."""
    from eeg.data.bnci008 import cohort_files, read_recording
    from models.evaluation.replay import aggregate, evaluate

    try:
        with typer.progressbar(cohort_files(get_data_dir(create=False)), label="Reading recordings") as paths:
            records = [read_recording(p) for p in paths]
        summary = aggregate(list(evaluate(records)))
        if output:
            summary.to_csv(output, index=False, float_format="%.6f", mode="x")
        typer.echo(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    except (OSError, ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


if __name__ == "__main__":
    app()
