"""CatBoost pools, device preflight, fitting and prediction."""

import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
import pyarrow as pa
from catboost import CatBoostRanker, Pool
from catboost.core import CatBoostError
from catboost.utils import get_gpu_device_count
from numpy.typing import NDArray

from avito_ranker.cache import Cache
from avito_ranker.config import ModelConfig, Settings
from avito_ranker.data import validate_feature_names
from avito_ranker.domain import Column, Contract, Device, DType, FeatureSchema, Metric, RankerError, Split
from avito_ranker.storage import FeedIndex, digest, key_database, read_json, write_json

SNAPSHOT_SIGNATURE = "snapshot_signature.json"
SNAPSHOT_NAME = "training.snapshot"


class Hardware(Contract):
    platform: str
    cpu: str
    logical_cpus: int | None
    visible_gpu_count: int | None = None
    selected_devices: tuple[int, ...] = ()
    cuda_visible_devices: str | None = None
    nvidia_smi: tuple[str, ...] = ()


def check_device(config: ModelConfig) -> Hardware:
    info = Hardware(
        platform=platform.platform(),
        cpu=platform.processor() or platform.machine(),
        logical_cpus=os.cpu_count(),
    )
    if config.device is Device.CPU:
        return info
    try:
        count = int(get_gpu_device_count())
    except CatBoostError as error:
        raise RankerError(f"CatBoost GPU preflight failed: {error}") from error
    if count <= 0:
        raise RankerError(
            "GPU requested, but CatBoost cannot see a CUDA device. Check the NVIDIA driver and visibility."
        )
    selected = config.devices if config.devices is not None else tuple(range(count))
    if max(selected) >= count:
        raise RankerError(f"GPU devices {selected} requested, but CatBoost sees only indices 0–{count - 1}")
    nvidia: tuple[str, ...] = ()
    if executable := shutil.which("nvidia-smi"):
        try:
            result = subprocess.run(
                [executable, "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            nvidia = tuple(result.stdout.splitlines())
        except (OSError, subprocess.SubprocessError):
            pass  # The CatBoost check above is authoritative for device availability.
    return Hardware(
        platform=info.platform,
        cpu=info.cpu,
        logical_cpus=info.logical_cpus,
        visible_gpu_count=count,
        selected_devices=selected,
        cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
        nvidia_smi=nvidia,
    )


class SnapshotSignature(Contract):
    catboost_version: str
    model: ModelConfig
    seed: int
    threads: int
    train_manifest_sha256: str
    val_manifest_sha256: str
    schema_sha256: str
    hardware: Hardware


def _snapshot_file(run_dir: Path) -> Path:
    path = run_dir.resolve() / "catboost" / SNAPSHOT_NAME
    if path.resolve() != path:
        raise RankerError(f"{path}: snapshot must be a regular path inside the run directory")
    return path


def check_snapshot(settings: Settings, train: Cache, val: Cache, hardware: Hardware, *, resume: bool) -> None:
    if not settings.model.snapshots.enabled:
        if resume:
            raise RankerError("--resume requires model.snapshots.enabled")
        return
    signature = SnapshotSignature(
        catboost_version=catboost.__version__,
        model=settings.model,
        seed=settings.seed,
        threads=settings.resources.threads,
        train_manifest_sha256=digest(train.manifest),
        val_manifest_sha256=digest(val.manifest),
        schema_sha256=digest(train.manifest.features.feature_schema),
        hardware=hardware,
    )
    path = settings.run_dir / SNAPSHOT_SIGNATURE
    if resume:
        if read_json(path, SnapshotSignature) != signature:
            raise RankerError(f"{path}: snapshot parameters, backend, feature schema or ordered data differ")
        snapshot = _snapshot_file(settings.run_dir)
        if not snapshot.is_file() or not snapshot.stat().st_size:
            raise RankerError(f"Missing or empty CatBoost snapshot: {snapshot}")
    else:
        write_json(path, signature)


_ARRAY_DTYPES = {DType.FLOAT32: np.float32, DType.INT64: np.int64, DType.STRING: object}


def _training_pool(cache: Cache, groups_seen: FeedIndex, threads: int) -> Pool:
    feature_schema = cache.manifest.features.feature_schema
    validate_feature_names(feature_schema)
    rows = cache.manifest.rows
    data = {spec.name: np.empty(rows, dtype=_ARRAY_DTYPES[spec.dtype]) for spec in feature_schema.columns}
    group_ids = np.empty(rows, dtype=np.int32)
    targets = np.empty(rows, dtype=np.int8)
    offset = 0
    for path, table in cache.tables(groups_seen):
        stop = offset + table.num_rows
        if stop > rows:
            raise RankerError(f"{cache.split} {path}: too many candidates for cache manifest")
        ids = table[Column.FEED_ID].to_numpy()
        labels = table[Column.TARGET].to_numpy()
        if not ((labels == 0) | (labels == 1)).all():
            raise RankerError(f"{cache.split} {path}, {Column.TARGET}: expected binary labels")
        group_ids[offset:stop] = ids
        targets[offset:stop] = labels
        for name, column in data.items():
            column[offset:stop] = table[name].to_numpy()
        offset = stop
    if offset != rows:
        raise RankerError(f"{cache.path}: Pool row count does not match manifest")
    return Pool(
        pd.DataFrame(data, copy=False),
        label=targets,
        group_id=group_ids,
        cat_features=feature_schema.categorical_indices,
        thread_count=threads,
    )


def fit_ranker(
    settings: Settings, train: Cache, val: Cache, hardware: Hardware, report: Callable[[str], None]
) -> CatBoostRanker:
    train.require(Split.TRAIN)
    val.require(Split.VAL, train.manifest.features)
    config = settings.model
    threads = settings.resources.threads
    report("Building CatBoost pools for train and val")
    with key_database(settings.run_dir) as connection:
        index = FeedIndex(connection)
        train_pool = _training_pool(train, index, threads)
        val_pool = _training_pool(val, index, threads)
    params: dict[str, str | int | float | list[str]] = {
        "task_type": config.device.value,
        "loss_function": config.loss_function,
        "eval_metric": config.primary_metric.catboost,
        "custom_metric": [metric.catboost for metric in Metric if metric is not config.primary_metric],
        "iterations": config.iterations,
        "learning_rate": config.learning_rate,
        "depth": config.depth,
        "l2_leaf_reg": config.l2_leaf_reg,
        "random_seed": settings.seed,
        "early_stopping_rounds": config.early_stopping_rounds,
        "use_best_model": config.use_best_model,
        "thread_count": threads,
        "boosting_type": "Plain",
        "max_ctr_complexity": 1,
        "nan_mode": "Min",
        "metric_period": 1,
        "verbose": config.log_period,
        "allow_writing_files": config.snapshots.enabled,
        "train_dir": str((settings.run_dir / "catboost").resolve()),
    }
    if config.device is Device.GPU:
        params["devices"] = ":".join(str(index) for index in hardware.selected_devices)
        if config.gpu_ram_part is not None:
            params["gpu_ram_part"] = config.gpu_ram_part
    if config.snapshots.enabled:
        params["save_snapshot"] = True
        params["snapshot_file"] = str(_snapshot_file(settings.run_dir))
        params["snapshot_interval"] = config.snapshots.interval_seconds

    def log(message: str) -> None:
        for line in message.splitlines():
            if line.strip():
                report(line)

    ranker = CatBoostRanker(**params)
    ranker.fit(train_pool, eval_set=val_pool, log_cout=log, log_cerr=log)
    return ranker


def raw_scores(
    ranker: CatBoostRanker, table: pa.Table, schema: FeatureSchema, threads: int
) -> NDArray[np.float64]:
    validate_feature_names(schema)
    data = pd.DataFrame({name: table[name].to_numpy() for name in schema.names}, copy=False)
    pool = Pool(data, cat_features=schema.categorical_indices, thread_count=threads)
    # CatBoostRanker in 1.2.10 returns raw scores through its CPU prediction method.
    return np.asarray(ranker.predict(pool, thread_count=threads), dtype=np.float64)
