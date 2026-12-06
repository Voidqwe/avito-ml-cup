"""Self-contained CatBoost model bundles with versioned JSON contracts."""

import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Literal, Self

from catboost import CatBoostRanker
from pydantic import ConfigDict, model_validator

from avito_ranker.cache import Cache, CacheIdentity, Checksum
from avito_ranker.config import FeatureConfig, Settings
from avito_ranker.domain import Contract, Device, FeatureSchema, FeatureState, Metric, RankerError, Split
from avito_ranker.evaluation import EvaluationReport
from avito_ranker.features import FeatureArtifacts
from avito_ranker.model import Hardware
from avito_ranker.storage import atomic_directory, digest, read_json, sha256, write_json

MODEL_FILE = "model.cbm"
CONFIG_FILE = "feature_config.json"
STATE_FILE = "feature_state.json"
SCHEMA_FILE = "feature_schema.json"
TRAINING_FILE = "training_config.json"
METRICS_FILE = "metrics.json"
METADATA_FILE = "metadata.json"
REPORT_FILE = "training_report.json"
PAYLOAD_FILES = (MODEL_FILE, CONFIG_FILE, STATE_FILE, SCHEMA_FILE, TRAINING_FILE, METRICS_FILE, REPORT_FILE)


class TrainingConfig(Contract):
    format_version: Literal[1] = 1
    settings: Settings


class TrainingInput(Contract):
    identity: CacheIdentity
    cache_key: Checksum
    manifest_sha256: Checksum
    feeds: int
    candidates: int

    @classmethod
    def from_cache(cls, cache: Cache) -> Self:
        manifest = cache.manifest
        return cls(
            identity=manifest.identity,
            cache_key=manifest.cache_key,
            manifest_sha256=digest(manifest),
            feeds=manifest.feeds,
            candidates=manifest.rows,
        )


class TrainingReport(Contract):
    tree_count: int
    best_iteration: int | None
    durations_seconds: dict[str, float]


class ModelMetadata(Contract):
    format_version: Literal[1] = 1
    features_sha256: Checksum
    state_sha256: Checksum
    checksums: dict[str, Checksum]
    training_inputs: dict[Split, TrainingInput]
    primary_metric: Metric
    best_iteration: int | None
    device: Device
    seed: int
    hardware: Hardware
    python: str
    packages: dict[str, str]
    commit: str | None

    @model_validator(mode="after")
    def required_artifacts(self) -> Self:
        if set(self.checksums) != set(PAYLOAD_FILES):
            raise ValueError("model metadata is missing required payload checksums")
        if set(self.training_inputs) != {Split.TRAIN, Split.VAL}:
            raise ValueError("model metadata must record train and val inputs")
        for split, item in self.training_inputs.items():
            if (
                item.identity.split is not split
                or item.identity.feature_sha256 != self.features_sha256
                or item.identity.state_sha256 != self.state_sha256
                or digest(item.identity) != item.cache_key
            ):
                raise ValueError(f"inconsistent training input {split}")
        return self


class ModelBundle(Contract):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    path: Path
    features: FeatureArtifacts
    metadata: ModelMetadata
    ranker: CatBoostRanker


def _commit() -> str | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / "pyproject.toml").is_file():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            capture_output=True,
            timeout=5,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def save_bundle(
    directory: Path,
    ranker: CatBoostRanker,
    settings: Settings,
    train: Cache,
    val: Cache,
    hardware: Hardware,
    metrics: EvaluationReport,
) -> ModelBundle:
    features = train.manifest.features
    with atomic_directory(directory) as staging:
        ranker.save_model(str(staging / MODEL_FILE))
        write_json(staging / CONFIG_FILE, features.config)
        write_json(staging / STATE_FILE, features.state)
        write_json(staging / SCHEMA_FILE, features.feature_schema)
        write_json(staging / TRAINING_FILE, TrainingConfig(settings=settings))
        write_json(staging / METRICS_FILE, metrics)
        write_json(
            staging / REPORT_FILE,
            TrainingReport(
                tree_count=ranker.tree_count_,
                best_iteration=metrics.best_iteration,
                durations_seconds=metrics.durations_seconds,
            ),
        )
        packages = (
            "avito-ranker",
            "catboost",
            "numpy",
            "pandas",
            "psutil",
            "pyarrow",
            "pydantic",
            "pydantic-settings",
            "pyyaml",
            "rich",
            "typer",
        )
        metadata = ModelMetadata(
            features_sha256=digest(features),
            state_sha256=digest(features.state),
            checksums={name: sha256(staging / name) for name in PAYLOAD_FILES},
            training_inputs={cache.split: TrainingInput.from_cache(cache) for cache in (train, val)},
            primary_metric=settings.model.primary_metric,
            best_iteration=metrics.best_iteration,
            device=settings.model.device,
            seed=settings.seed,
            hardware=hardware,
            python=platform.python_version(),
            packages={package: version(package) for package in packages},
            commit=_commit(),
        )
        write_json(staging / METADATA_FILE, metadata)
        bundle = load_bundle(staging)
    return bundle.model_copy(update={"path": directory})


def load_bundle(directory: Path) -> ModelBundle:
    metadata = read_json(directory / METADATA_FILE, ModelMetadata)
    for name, checksum in metadata.checksums.items():
        path = directory / name
        if not path.is_file() or sha256(path) != checksum:
            raise RankerError(f"{path}: missing or invalid model bundle checksum")
    features = FeatureArtifacts(
        config=read_json(directory / CONFIG_FILE, FeatureConfig),
        state=read_json(directory / STATE_FILE, FeatureState),
        feature_schema=read_json(directory / SCHEMA_FILE, FeatureSchema),
    )
    if metadata.features_sha256 != digest(features) or metadata.state_sha256 != digest(features.state):
        raise RankerError(f"{directory}: feature artifacts or fitted state do not match model metadata")
    training = read_json(directory / TRAINING_FILE, TrainingConfig).settings
    metrics = read_json(directory / METRICS_FILE, EvaluationReport)
    report = read_json(directory / REPORT_FILE, TrainingReport)
    if (
        training.features != features.config
        or training.model.primary_metric is not metadata.primary_metric
        or training.model.device is not metadata.device
        or training.seed != metadata.seed
        or metrics.primary_metric is not metadata.primary_metric
        or metrics.best_iteration != metadata.best_iteration
        or report.best_iteration != metadata.best_iteration
    ):
        raise RankerError(f"{directory}: training configuration, report and metadata disagree")
    ranker = CatBoostRanker()
    ranker.load_model(str(directory / MODEL_FILE))
    if (
        ranker.feature_names_ != features.feature_schema.names
        or ranker.get_cat_feature_indices() != features.feature_schema.categorical_indices
        or ranker.tree_count_ != report.tree_count
    ):
        raise RankerError(f"{directory}: model does not match the saved feature schema or tree count")
    return ModelBundle(path=directory, features=features, metadata=metadata, ranker=ranker)
