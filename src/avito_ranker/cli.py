"""Typer and Rich entry points for the ranking pipeline."""

import sqlite3
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import pyarrow as pa
import typer
import yaml
from catboost import CatBoostError
from pydantic import BaseModel
from rich.console import Console

from avito_ranker import application
from avito_ranker.config import load_settings
from avito_ranker.domain import Device, RankerError, Split
from avito_ranker.smoke import smoke as smoke_pipeline
from avito_ranker.submission import validate_submission as check_submission

app = typer.Typer(no_args_is_help=True, help="Prepare, train and apply an Avito ML Cup ranker.")
console = Console()
stderr = Console(stderr=True)

Config = Annotated[Path | None, typer.Option(help="Path to a YAML configuration.")]
DataDir = Annotated[Path | None, typer.Option(help="Root of the unpacked competition data.")]
CacheDir = Annotated[Path | None, typer.Option(help="Root for feature caches and temporary key checks.")]
RunDir = Annotated[Path | None, typer.Option(help="Directory for run artifacts.")]
Threads = Annotated[int | None, typer.Option(min=1, help="Number of CatBoost CPU threads.")]
Splits = Annotated[
    list[Split] | None, typer.Option("--split", help="Split to process. Repeat to select multiple.")
]
Resume = Annotated[
    bool, typer.Option(help="Continue from a compatible CatBoost snapshot in the run directory.")
]


def _progress(message: str) -> None:
    stderr.print(message, markup=False, highlight=False)


def _show(result: BaseModel) -> None:
    console.print_json(data=result.model_dump(mode="json"), ensure_ascii=True)


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except (
        OSError,
        ValueError,
        sqlite3.Error,
        CatBoostError,
        pa.ArrowException,
        yaml.YAMLError,
        subprocess.SubprocessError,
    ) as error:
        stderr.print(str(error), style="red", markup=False, highlight=False)
        raise typer.Exit(1) from None


@app.command()
def inspect(
    config: Config = None,
    data_dir: DataDir = None,
    cache_dir: CacheDir = None,
    run_dir: RunDir = None,
    split: Splits = None,
    cache_manifest: Annotated[
        list[Path] | None, typer.Option(help="Inspect selected prepared manifests.")
    ] = None,
) -> None:
    """Check input schemas and estimate resource needs, or inspect cached counts."""
    with _errors():
        if split and cache_manifest:
            raise RankerError("choose --split or --cache-manifest for inspect")
        settings = load_settings(config, data_dir=data_dir, cache_dir=cache_dir, run_dir=run_dir)
        _show(application.inspect(settings, split or tuple(Split), cache_manifest or ()))


@app.command()
def prepare(
    config: Config = None,
    data_dir: DataDir = None,
    cache_dir: CacheDir = None,
    split: Splits = None,
    state_manifest: Annotated[
        Path | None, typer.Option(help="Reuse fitted state from a train cache.")
    ] = None,
    model_dir: Annotated[Path | None, typer.Option(help="Reuse fitted state from a model bundle.")] = None,
) -> None:
    """Fit train feature state and write whole-feed Parquet caches."""
    with _errors():
        settings = load_settings(config, data_dir=data_dir, cache_dir=cache_dir)
        manifests = application.prepare(settings, split or tuple(Split), _progress, state_manifest, model_dir)
        console.print_json(
            data={part.value: str(path) for part, path in manifests.items()}, ensure_ascii=True
        )


@app.command()
def train(
    train_manifest: Annotated[Path, typer.Option(help="Path to the prepared train manifest.")],
    val_manifest: Annotated[Path, typer.Option(help="Path to the prepared validation manifest.")],
    config: Config = None,
    run_dir: RunDir = None,
    threads: Threads = None,
    resume: Resume = False,
) -> None:
    """Fit a CatBoost ranker from verified caches and save its model bundle."""
    with _errors():
        settings = load_settings(config, run_dir=run_dir, threads=threads)
        bundle = application.train(settings, train_manifest, val_manifest, _progress, resume=resume)
        _show(bundle.metadata)


@app.command()
def evaluate(
    model_dir: Annotated[Path, typer.Option(help="Directory containing a saved model bundle.")],
    val_manifest: Annotated[Path, typer.Option(help="Path to the prepared validation manifest.")],
    config: Config = None,
    run_dir: RunDir = None,
    threads: Threads = None,
) -> None:
    """Score the validation cache and compute independent NDCG metrics."""
    with _errors():
        settings = load_settings(config, run_dir=run_dir, threads=threads)
        _show(application.evaluate(settings, model_dir, val_manifest, _progress))


@app.command()
def predict(
    model_dir: Annotated[Path, typer.Option(help="Directory containing a saved model bundle.")],
    output: Annotated[Path, typer.Option(help="Destination for a new validated submission Parquet.")],
    config: Config = None,
    data_dir: DataDir = None,
    cache_dir: CacheDir = None,
    threads: Threads = None,
    test_manifest: Annotated[Path | None, typer.Option(help="Use a prepared test cache.")] = None,
    sample: Annotated[Path | None, typer.Option(help="Override the sample submission path.")] = None,
) -> None:
    """Score complete test data on CPU using the bundle's frozen features."""
    with _errors():
        settings = load_settings(config, data_dir=data_dir, cache_dir=cache_dir, threads=threads)
        _show(
            application.predict(
                settings, model_dir, output, _progress, test_manifest=test_manifest, sample=sample
            )
        )


@app.command()
def validate_submission(
    submission: Annotated[Path, typer.Option(help="Submission Parquet to validate.")],
    sample: Annotated[Path, typer.Option(help="Sample submission Parquet containing all expected keys.")],
    scratch_dir: Annotated[
        Path | None, typer.Option(help="Directory for a temporary SQLite key index.")
    ] = None,
) -> None:
    """Validate the schema, score precision and exact coverage of sample keys."""
    with _errors():
        resources = load_settings().resources
        _show(
            check_submission(
                submission,
                sample,
                scratch_dir or submission.resolve().parent,
                resources.validation_batch_rows,
            )
        )


@app.command()
def run(
    config: Config = None,
    data_dir: DataDir = None,
    cache_dir: CacheDir = None,
    run_dir: RunDir = None,
    threads: Threads = None,
    dry_run: Annotated[bool, typer.Option(help="Check the inputs and show the plan.")] = False,
    resume: Resume = False,
) -> None:
    """Run preflight, train, evaluate and produce a validated test submission."""
    with _errors():
        settings = load_settings(
            config, data_dir=data_dir, cache_dir=cache_dir, run_dir=run_dir, threads=threads
        )
        _show(application.run(settings, _progress, dry_run=dry_run, resume=resume))


@app.command()
def quick(
    device: Annotated[
        Device, typer.Option(case_sensitive=False, help="Device for trial training.")
    ] = Device.CPU,
    data_dir: DataDir = None,
    run_dir: RunDir = None,
    threads: Threads = None,
) -> None:
    """Train on a short prefix of real data and print validation NDCG."""
    with _errors():
        directory = run_dir or Path("runs") / f"quick-{device.value.lower()}"
        settings = load_settings(data_dir=data_dir, run_dir=directory, threads=threads)
        _show(application.quick(settings, device, _progress))


@app.command()
def smoke(
    work_dir: Annotated[Path, typer.Option(help="New or empty working directory for synthetic files.")],
    config: Config = None,
) -> None:
    """Exercise the CPU pipeline and replay a relocated model in a new process."""
    with _errors():
        _show(smoke_pipeline(work_dir, config, _progress))
