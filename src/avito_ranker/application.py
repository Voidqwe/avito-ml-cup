"""Composition of the command-line pipeline stages."""

import shutil
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostRanker
from psutil import virtual_memory

from avito_ranker.bundle import (
    METRICS_FILE,
    TRAINING_FILE,
    ModelBundle,
    TrainingConfig,
    load_bundle,
    save_bundle,
)
from avito_ranker.cache import Cache, prepare_cache
from avito_ranker.config import FingerprintMode, Limits, ModelConfig, Settings
from avito_ranker.data import Source, require_inputs, sample_path, validate_source_keys
from avito_ranker.domain import (
    Column,
    Contract,
    Device,
    DType,
    FeatureGroup,
    Metric,
    RankerError,
    Split,
    Stage,
)
from avito_ranker.evaluation import EvaluationReport, Evaluator, MetricSummary
from avito_ranker.features import FeatureArtifacts, fit_state
from avito_ranker.model import Hardware, check_device, check_snapshot, fit_ranker, raw_scores
from avito_ranker.storage import FeedIndex, atomic_file, exclusive_lock, key_database, write_json
from avito_ranker.submission import (
    SUBMISSION_SCHEMA,
    SubmissionReport,
    check_header,
    score_table,
    validate_submission,
)

Progress = Callable[[str], None]
VAL_PREDICTIONS = "validation_predictions.parquet"
SUBMISSION = "submission.parquet"
MODEL_DIRECTORY = "model"


class SplitInspection(Contract):
    files: dict[str, int]
    source_feeds: int
    selected_feeds: int
    sampled_feeds: int
    candidates: int
    exact: bool
    numeric_matrix_bytes_lower_bound: int
    cache_manifest: Path | None = None


class Inspection(Contract):
    hardware: Hardware
    available_ram_bytes: int
    free_disk_bytes: dict[str, int]
    feature_count: int
    estimated_features: bool
    splits: dict[Split, SplitInspection]
    sample: Path | None
    stages: tuple[Stage, ...] = ()


class RunReport(Contract):
    model_dir: Path
    submission: Path
    submission_rows: int
    cache_manifests: dict[Split, Path]
    validation: EvaluationReport
    durations_seconds: dict[str, float]


class QuickReport(Contract):
    run_dir: Path
    train_feeds: int
    validation: MetricSummary
    elapsed_seconds: float


def _free_disk(path: Path) -> int:
    while not path.exists():
        if path.parent == path:
            raise RankerError(f"{path}: drive or filesystem root is not accessible")
        path = path.parent
    return shutil.disk_usage(path).free


def _check_splits(splits: Sequence[Split]) -> None:
    if not splits or len(set(splits)) != len(splits):
        raise RankerError("choose one or more distinct splits")


def _sources(settings: Settings, splits: Sequence[Split], sample: bool = False) -> dict[Split, Source]:
    _check_splits(splits)
    require_inputs(settings.data_dir, splits, sample=sample)
    if sample:
        check_header(sample_path(settings.data_dir), sample=True)
    return {split: Source(settings.data_dir, split) for split in splits}


def _compatible_feature_config(settings: Settings, features: FeatureArtifacts) -> None:
    if "features" in settings.model_fields_set and settings.features != features.config:
        raise RankerError("configured feature settings differ from the supplied cache or model bundle")


def _inspect(
    settings: Settings,
    hardware: Hardware,
    sources: dict[Split, Source],
    cached: Sequence[Cache],
    sample: Path | None,
    stages: tuple[Stage, ...] = (),
) -> Inspection:
    sampled = {
        split: [
            feed
            for _, feed in source.feeds(
                settings.resources.read_batch_feeds, settings.resources.inspect_sample_feeds
            )
        ]
        for split, source in sources.items()
    }
    features = (
        cached[0].manifest.features
        if cached
        else FeatureArtifacts.create(
            settings.features, fit_state(settings.features, sampled.get(Split.TRAIN, []))
        )
    )
    width = sum(spec.dtype is DType.FLOAT32 for spec in features.feature_schema.columns)
    results = {}
    for split, source in sources.items():
        selection = settings.limits.for_split(split)
        feeds = min(selection or source.total_feeds, source.total_feeds)
        example = sampled[split][:feeds]
        rows = sum(len(feed.item_id) for feed in example)
        projected = round(feeds * rows / len(example))
        results[split] = SplitInspection(
            files={str(path): path.stat().st_size for path in source.files},
            source_feeds=source.total_feeds,
            selected_feeds=feeds,
            sampled_feeds=len(example),
            exact=len(example) == feeds,
            candidates=projected,
            numeric_matrix_bytes_lower_bound=4 * projected * width,
        )
    for cache in cached:
        cache.require(cache.split, features)
        manifest = cache.manifest
        results[cache.split] = SplitInspection(
            files={item.path: item.size_bytes for item in manifest.identity.inputs.files},
            source_feeds=manifest.identity.inputs.source_feeds,
            selected_feeds=manifest.feeds,
            sampled_feeds=0,
            exact=True,
            candidates=manifest.rows,
            numeric_matrix_bytes_lower_bound=4 * manifest.rows * width,
            cache_manifest=cache.path,
        )
    return Inspection(
        hardware=hardware,
        available_ram_bytes=virtual_memory().available,
        free_disk_bytes={
            str(path): _free_disk(path) for path in (settings.data_dir, settings.cache_dir, settings.run_dir)
        },
        feature_count=len(features.feature_schema.columns),
        estimated_features=not cached and FeatureGroup.EVENTS in settings.features.groups,
        splits=results,
        sample=sample,
        stages=stages,
    )


def inspect(settings: Settings, splits: Sequence[Split], manifests: Sequence[Path] = ()) -> Inspection:
    hardware = check_device(settings.model)
    if manifests:
        caches = [Cache(path, verify_files=False) for path in manifests]
        _check_splits([cache.split for cache in caches])
        return _inspect(settings, hardware, {}, caches, None)
    needs_sample = Split.TEST in splits
    sources = _sources(settings, splits, needs_sample)
    return _inspect(settings, hardware, sources, (), sample_path(settings.data_dir) if needs_sample else None)


def _check_raw_ids(settings: Settings, sources: dict[Split, Source]) -> None:
    with key_database(settings.cache_dir) as connection:
        validate_source_keys(tuple(sources.values()), connection, settings.resources.validation_batch_rows)


def _fit_features(settings: Settings, train: Source) -> FeatureArtifacts:
    feeds = (
        feed
        for _, feed in train.feeds(
            settings.resources.read_batch_feeds, settings.limits.for_split(Split.TRAIN)
        )
    )
    return FeatureArtifacts.create(settings.features, fit_state(settings.features, feeds))


def prepare(
    settings: Settings,
    splits: Sequence[Split],
    report: Progress,
    state_manifest: Path | None = None,
    model_dir: Path | None = None,
) -> dict[Split, Path]:
    if state_manifest and model_dir:
        raise RankerError("choose one of --state-manifest and --model-dir")
    if Split.TRAIN in splits and (state_manifest or model_dir):
        raise RankerError("preparing train fits its own state, omit --state-manifest and --model-dir")
    if Split.TRAIN not in splits and not (state_manifest or model_dir):
        raise RankerError("preparing val/test requires --state-manifest from train or --model-dir")
    sources = _sources(settings, splits)
    caches = _prepare_caches(settings, sources, report, state_manifest=state_manifest, model_dir=model_dir)
    return {split: cache.path for split, cache in caches.items()}


def _prepare_caches(
    settings: Settings,
    sources: dict[Split, Source],
    report: Progress,
    *,
    state_manifest: Path | None = None,
    model_dir: Path | None = None,
) -> dict[Split, Cache]:
    signatures = {split: source.stat_signature() for split, source in sources.items()}
    _check_raw_ids(settings, sources)
    if state_manifest:
        reference = Cache(state_manifest)
        reference.require(Split.TRAIN)
        features = reference.manifest.features
    elif model_dir:
        features = load_bundle(model_dir).features
    else:
        features = _fit_features(settings, sources[Split.TRAIN])
    _compatible_feature_config(settings, features)
    results = {}
    for split, source in sources.items():
        _check_source_signature(source, signatures[split])
        results[split] = prepare_cache(settings, source, features, report)
    return results


def _check_source_signature(source: Source, signature: tuple[tuple[int, ...], ...]) -> None:
    if source.stat_signature() != signature:
        raise RankerError(f"{source.split}: input files changed after validation")


@contextmanager
def _owned_run(directory: Path, progress: Progress, *, resume: bool = False) -> Iterator[Progress]:
    with exclusive_lock(directory.parent / ".locks" / f"{directory.name}.lock"):
        if resume:
            if not directory.is_dir() or (directory / MODEL_DIRECTORY).exists():
                raise RankerError(
                    f"{directory}: --resume requires an interrupted training run without a saved bundle"
                )
        elif directory.exists() and any(directory.iterdir()):
            raise RankerError(
                f"{directory}: run directory is not empty, choose a new --run-dir or use --resume"
            )
        directory.mkdir(parents=True, exist_ok=True)

        def log(message: str) -> None:
            with (directory / "run.log").open("a", encoding="utf-8") as stream:
                stream.write(f"{datetime.now(UTC).isoformat(timespec='seconds')} {message}\n")
            progress(message)

        yield log


def _evaluate_cache(
    settings: Settings,
    val: Cache,
    ranker: CatBoostRanker,
    primary: Metric,
    best_iteration: int | None,
    timings: dict[str, float],
    *,
    replace: bool = False,
) -> EvaluationReport:
    started = perf_counter()
    evaluator = Evaluator()
    schema = val.manifest.features.feature_schema
    with (
        atomic_file(settings.run_dir / VAL_PREDICTIONS, replace=replace) as temporary,
        key_database(settings.run_dir) as connection,
        pq.ParquetWriter(
            temporary,
            SUBMISSION_SCHEMA.append(pa.field(Column.TARGET, pa.int8(), nullable=False)),
            compression="zstd",
        ) as writer,
    ):
        for _, table in val.tables(FeedIndex(connection)):
            predictions = score_table(
                table, raw_scores(ranker, table, schema, settings.resources.threads), labeled=True
            )
            evaluator.add(table, predictions)
            writer.write_table(predictions)
    timings[Stage.EVALUATE] = perf_counter() - started
    evaluation = evaluator.finish(primary, best_iteration, timings.copy())
    write_json(settings.run_dir / METRICS_FILE, evaluation, replace=replace)
    return evaluation


def _training_settings(settings: Settings, train: Cache, val: Cache) -> Settings:
    train.require(Split.TRAIN)
    features = train.manifest.features
    val.require(Split.VAL, features)
    _compatible_feature_config(settings, features)
    limits = Limits(
        train=train.manifest.identity.selection.limit,
        val=val.manifest.identity.selection.limit,
        test=settings.limits.test,
    )
    if "limits" in settings.model_fields_set:
        for split in (Split.TRAIN, Split.VAL):
            if split.value in settings.limits.model_fields_set and (
                limits.for_split(split) != settings.limits.for_split(split)
            ):
                raise RankerError(f"{split}: configured feed limit differs from the supplied cache selection")
    return settings.model_copy(update={"features": features.config, "limits": limits})


def _train(
    settings: Settings,
    train_cache: Cache,
    val_cache: Cache,
    hardware: Hardware,
    report: Progress,
    timings: dict[str, float],
    *,
    resume: bool,
) -> tuple[ModelBundle, EvaluationReport]:
    settings = _training_settings(settings, train_cache, val_cache)
    check_snapshot(settings, train_cache, val_cache, hardware, resume=resume)
    write_json(settings.run_dir / TRAINING_FILE, TrainingConfig(settings=settings), replace=resume)
    started = perf_counter()
    ranker = fit_ranker(settings, train_cache, val_cache, hardware, report)
    timings[Stage.TRAIN] = perf_counter() - started
    best = ranker.get_best_iteration()
    report("Evaluating validation scores at float32 precision")
    metrics = _evaluate_cache(
        settings, val_cache, ranker, settings.model.primary_metric, best, timings, replace=resume
    )
    bundle = save_bundle(
        settings.run_dir / MODEL_DIRECTORY, ranker, settings, train_cache, val_cache, hardware, metrics
    )
    report(f"Model bundle → {bundle.path}")
    return bundle, metrics


def train(
    settings: Settings, train_manifest: Path, val_manifest: Path, progress: Progress, *, resume: bool = False
) -> ModelBundle:
    hardware = check_device(settings.model)
    with _owned_run(settings.run_dir, progress, resume=resume) as report:
        bundle, _ = _train(
            settings, Cache(train_manifest), Cache(val_manifest), hardware, report, {}, resume=resume
        )
    return bundle


def quick(settings: Settings, device: Device, progress: Progress) -> QuickReport:
    """Train and score a small prefix of the real train and validation splits."""
    started = perf_counter()
    limits = Limits(train=512, val=128)
    model = ModelConfig(
        device=device,
        gpu_ram_part=0.8 if device is Device.GPU else None,
        devices=(0,) if device is Device.GPU else None,
        iterations=10,
        depth=4,
        log_period=1,
    )
    settings = settings.model_copy(
        update={
            "limits": limits,
            "model": model,
            "cache_dir": settings.cache_dir / "quick",
            "fingerprint_mode": FingerprintMode.STAT,
        }
    )
    hardware = check_device(model)
    splits = (Split.TRAIN, Split.VAL)
    require_inputs(settings.data_dir, splits)
    sources = {
        split: Source(settings.data_dir, split, prefix_limit=limits.for_split(split)) for split in splits
    }
    with _owned_run(settings.run_dir, progress) as report:
        report(f"Quick {device} run: up to {limits.train} train feeds and {limits.val} validation feeds")
        prepare_started = perf_counter()
        caches = _prepare_caches(settings, sources, report)
        prepared = perf_counter() - prepare_started
        _, evaluation = _train(
            settings,
            caches[Split.TRAIN],
            caches[Split.VAL],
            hardware,
            report,
            {Stage.PREPARE.value: prepared},
            resume=False,
        )
    return QuickReport(
        run_dir=settings.run_dir,
        train_feeds=caches[Split.TRAIN].manifest.feeds,
        validation=evaluation.overall,
        elapsed_seconds=perf_counter() - started,
    )


def evaluate(settings: Settings, model_dir: Path, val_manifest: Path, progress: Progress) -> EvaluationReport:
    bundle = load_bundle(model_dir)
    _compatible_feature_config(settings, bundle.features)
    val = Cache(val_manifest)
    val.require(Split.VAL, bundle.features)
    with _owned_run(settings.run_dir, progress) as report:
        report(f"Evaluating {bundle.path} on {val.path}")
        return _evaluate_cache(
            settings, val, bundle.ranker, bundle.metadata.primary_metric, bundle.metadata.best_iteration, {}
        )


def _predict_cache(
    settings: Settings,
    bundle: ModelBundle,
    test: Cache,
    sample: Path,
    output: Path,
    report: Progress,
    timings: dict[str, float] | None = None,
) -> SubmissionReport:
    test.require(Split.TEST, bundle.features)
    if test.manifest.identity.selection.debug:
        raise RankerError(f"{test.path}: debug test cache cannot produce a full submission")
    report(f"Scoring {test.manifest.rows:,} test candidates on CPU")
    started = perf_counter()
    with atomic_file(output) as temporary:
        with (
            key_database(settings.cache_dir) as connection,
            pq.ParquetWriter(temporary, SUBMISSION_SCHEMA, compression="zstd") as writer,
        ):
            for _, table in test.tables(FeedIndex(connection)):
                writer.write_table(
                    score_table(
                        table,
                        raw_scores(
                            bundle.ranker, table, bundle.features.feature_schema, settings.resources.threads
                        ),
                    )
                )
        report(f"Validating exact submission keys against {sample}")
        validation_started = perf_counter()
        if timings is not None:
            timings[Stage.PREDICT] = validation_started - started
        result = validate_submission(
            temporary, sample, settings.cache_dir, settings.resources.validation_batch_rows
        )
        if timings is not None:
            timings[Stage.VALIDATE_SUBMISSION] = perf_counter() - validation_started
    report(f"Validated {result.rows:,} submission rows → {output}")
    return result


def predict(
    settings: Settings,
    model_dir: Path,
    output: Path,
    report: Progress,
    *,
    test_manifest: Path | None = None,
    sample: Path | None = None,
) -> SubmissionReport:
    if output.exists():
        raise FileExistsError(output)
    if settings.limits.test is not None:
        raise RankerError("predict requires a complete test set, remove limits.test")
    bundle = load_bundle(model_dir)
    _compatible_feature_config(settings, bundle.features)
    chosen_sample = sample or sample_path(settings.data_dir)
    if test_manifest:
        check_header(chosen_sample, sample=True)
        test = Cache(test_manifest)
    else:
        sources = _sources(settings, (Split.TEST,), sample=sample is None)
        if sample is not None:
            check_header(chosen_sample, sample=True)
        source = sources[Split.TEST]
        signature = source.stat_signature()
        _check_raw_ids(settings, sources)
        _check_source_signature(source, signature)
        test = prepare_cache(settings, source, bundle.features, report)
    return _predict_cache(settings, bundle, test, chosen_sample, output, report)


def run(
    settings: Settings, progress: Progress, *, dry_run: bool = False, resume: bool = False
) -> RunReport | Inspection:
    if settings.limits.test is not None:
        raise RankerError("run requires a complete test set, remove limits.test")
    if resume and not settings.model.snapshots.enabled:
        raise RankerError("--resume requires model.snapshots.enabled")
    started = perf_counter()
    hardware = check_device(settings.model)
    sources = _sources(settings, tuple(Split), sample=True)
    sample = sample_path(settings.data_dir)
    inspection = _inspect(
        settings,
        hardware,
        sources,
        (),
        sample,
        (
            Stage.INSPECT,
            Stage.PREPARE,
            Stage.TRAIN,
            Stage.EVALUATE,
            Stage.PREPARE,
            Stage.PREDICT,
            Stage.VALIDATE_SUBMISSION,
        ),
    )
    if dry_run:
        return inspection
    progress(
        f"Preflight {settings.model.device}: ~{inspection.feature_count} features, "
        f"{inspection.available_ram_bytes / 2**30:.1f} GiB available RAM"
    )
    with _owned_run(settings.run_dir, progress, resume=resume) as report:
        signatures = {split: source.stat_signature() for split, source in sources.items()}
        _check_raw_ids(settings, sources)
        timings = {Stage.INSPECT.value: perf_counter() - started}
        started = perf_counter()
        features = _fit_features(settings, sources[Split.TRAIN])
        caches = {}
        for split in (Split.TRAIN, Split.VAL):
            _check_source_signature(sources[split], signatures[split])
            caches[split] = prepare_cache(settings, sources[split], features, report)
        timings[Stage.PREPARE] = perf_counter() - started
        bundle, metrics = _train(
            settings, caches[Split.TRAIN], caches[Split.VAL], hardware, report, timings, resume=resume
        )
        started = perf_counter()
        _check_source_signature(sources[Split.TEST], signatures[Split.TEST])
        caches[Split.TEST] = prepare_cache(settings, sources[Split.TEST], bundle.features, report)
        timings["prepare_test"] = perf_counter() - started
        output = settings.run_dir / SUBMISSION
        submission = _predict_cache(settings, bundle, caches[Split.TEST], sample, output, report, timings)
        result = RunReport(
            model_dir=bundle.path,
            submission=output,
            submission_rows=submission.rows,
            cache_manifests={split: cache.path for split, cache in caches.items()},
            validation=metrics,
            durations_seconds=timings,
        )
        write_json(settings.run_dir / "run.json", result)
    return result
