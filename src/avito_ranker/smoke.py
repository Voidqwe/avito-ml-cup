"""Generate a standalone competition fixture and exercise the full CPU workflow."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from avito_ranker.application import Progress, RunReport, run
from avito_ranker.config import ModelConfig, Resources, Settings, load_settings
from avito_ranker.data import DATA_MEMMAP, DATA_META, IMPRESSIONS, sample_path
from avito_ranker.domain import BIN_FEATURES, EMBEDDING_DIM, Column, Contract, Device, RankerError, Split
from avito_ranker.submission import SUBMISSION_SCHEMA


class SmokeReport(Contract):
    run: RunReport
    replay_submission: Path
    replay_matches: bool


def _vectors() -> np.ndarray[tuple[int, int], np.dtype[np.int8]]:
    vectors = np.zeros((6, EMBEDDING_DIM), dtype=np.int8)
    vectors[0, 0] = 127
    vectors[1, 1] = 127
    vectors[2, 0] = -127
    vectors[4, :2] = (90, 90)
    vectors[5] = 127
    return vectors


def _fixture_table(
    split: Split, split_index: int, ids: np.ndarray[tuple[int], np.dtype[np.int64]]
) -> pa.Table:
    n_feeds = {Split.TRAIN: 18, Split.VAL: 6, Split.TEST: 5}[split]
    rows = []
    for index in range(n_feeds):
        feed_id = 1000 * (split_index + 1) + index
        history_length = (0, 41, 7, 2)[index % 4]
        recent = np.arange(history_length)
        categories = [1, 2, 1, 0, 3, 2]
        user_vector = _vectors()[index % 2].tolist()
        row: dict[str, object] = {
            Column.FEED_ID: feed_id,
            Column.TIMESTAMP: 1_735_689_600 + (index % 2) * 86400,
            Column.USER_ID: index,
            Column.ITEM_ID: [11, 12, 13, 0, 15, 16],
            Column.CATEGORY_ID: categories,
            Column.ITEM_INDEX: [int(ids[0]), int(ids[1]), int(ids[2]), -1, int(ids[3]), int(ids[5])],
            Column.USER_EMBEDDING: user_vector,
            Column.HISTORY_ITEM: [int((0, 11, 11, 13, 12)[j % 5]) for j in recent],
            Column.HISTORY_CATEGORY: [int((0, 1, 1, 1, 2)[j % 5]) for j in recent],
            Column.HISTORY_TYPE: [int((0, 1, 2, 1, 2 + split_index)[j % 5]) for j in recent],
            Column.HISTORY_SOURCE: [int((0, 2, 2, 0, 3 + split_index)[j % 5]) for j in recent],
            Column.HISTORY_INDEX: [int((-1, ids[0], ids[4], ids[2], ids[1])[j % 5]) for j in recent],
        }
        relevant = index % 2
        for channel, name in enumerate(BIN_FEATURES):
            row[name] = [
                None
                if item == 3 and channel == 0
                else (0.85 if item == relevant else 0.05 * (item + (index % 3) + channel))
                for item in range(len(categories))
            ]
        if split.labeled:
            row[Column.TARGET] = [int(item == relevant and index % 6 != 5) for item in range(len(categories))]
        if split is Split.TRAIN:
            row[Column.POS] = list(range(len(categories)))
        rows.append(row)
    scalar_types: dict[str, pa.DataType] = {
        Column.FEED_ID: pa.int32(),
        Column.TIMESTAMP: pa.int64(),
        Column.USER_ID: pa.int32(),
    }
    arrays = []
    for name in rows[0]:
        if name in scalar_types:
            kind = scalar_types[name]
        elif name in BIN_FEATURES:
            kind = pa.list_(pa.float32())
        elif name == Column.USER_EMBEDDING:
            kind = pa.list_(pa.int8(), EMBEDDING_DIM)
        else:
            kind = pa.list_(pa.int32())
        arrays.append(pa.array([row[name] for row in rows], type=kind))
    return pa.Table.from_arrays(arrays, names=list(rows[0]))


def generate_competition(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=False)
    for split_index, split in enumerate(Split):
        directory = root / split
        (directory / IMPRESSIONS).mkdir(parents=True)
        (directory / DATA_MEMMAP).parent.mkdir()
        order = np.roll(np.arange(6, dtype=np.int64), split_index)
        vectors = _vectors()[order]
        vectors.tofile(directory / DATA_MEMMAP)
        (directory / DATA_META).write_text('{"dtype":"int8","shape":[6,128],"order":"C"}\n', encoding="utf-8")
        feeds = _fixture_table(split, split_index, np.argsort(order))
        middle = feeds.num_rows // 2
        pq.write_table(feeds.slice(0, middle), directory / IMPRESSIONS / "part-000.parquet")
        pq.write_table(feeds.slice(middle), directory / IMPRESSIONS / "part-001.parquet")
        if split is Split.TEST:
            pairs = [(row[Column.FEED_ID], item) for row in feeds.to_pylist() for item in row[Column.ITEM_ID]]
            pairs.reverse()
            feed_ids, item_ids = zip(*pairs, strict=True)
            pq.write_table(
                pa.Table.from_arrays(
                    [
                        pa.array(feed_ids, type=pa.int32()),
                        pa.array(item_ids, type=pa.int32()),
                        pa.array(np.zeros(len(pairs), dtype=np.float32)),
                    ],
                    schema=SUBMISSION_SCHEMA,
                ),
                sample_path(root),
            )


def smoke(work_dir: Path, config: Path | None, progress: Progress) -> SmokeReport:
    work_dir = work_dir.resolve()
    data, cache, run_dir = (work_dir / name for name in ("competition", "cache", "run"))
    settings = (
        load_settings(config, data_dir=data, cache_dir=cache, run_dir=run_dir)
        if config
        else Settings(
            data_dir=data,
            cache_dir=cache,
            run_dir=run_dir,
            model=ModelConfig(
                iterations=6, depth=3, early_stopping_rounds=3, log_period=1, use_best_model=False
            ),
            resources=Resources(
                threads=2,
                read_batch_feeds=2,
                shard_feeds=3,
                shard_rows=18,
                similarity_rows=3,
                validation_batch_rows=7,
                inspect_sample_feeds=3,
            ),
        )
    )
    if settings.model.device is not Device.CPU or settings.model.iterations > 20:
        raise RankerError("smoke requires a CPU config with at most 20 iterations")
    if work_dir.exists() and any(work_dir.iterdir()):
        raise RankerError(f"{work_dir}: smoke requires a new or empty directory")
    generate_competition(data)
    result = run(settings, progress)
    if not isinstance(result, RunReport):
        raise RankerError("smoke did not execute the full pipeline")
    relocated = work_dir / "relocated"
    model = relocated / "bundle"
    test_only = relocated / "competition"
    shutil.copytree(result.model_dir, model)
    shutil.copytree(data / Split.TEST, test_only / Split.TEST)
    shutil.copy2(sample_path(data), sample_path(test_only))
    replay = relocated / "submission.parquet"
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "avito_ranker",
        "predict",
        "--model-dir",
        str(model),
        "--data-dir",
        str(test_only),
        "--cache-dir",
        str(relocated / "cache"),
        "--threads",
        str(settings.resources.threads),
        "--output",
        str(replay),
    ]
    progress("Reloading the relocated bundle and scoring test in a fresh Python process")
    process = subprocess.run(
        command, cwd=relocated, capture_output=True, encoding="utf-8", timeout=120, check=False
    )
    if process.returncode:
        raise RankerError(f"portable bundle replay failed with code {process.returncode}\n{process.stderr}")
    if not pq.read_table(result.submission).equals(pq.read_table(replay)):
        raise RankerError("portable bundle replay produced different scores")
    return SmokeReport(run=result, replay_submission=replay, replay_matches=True)
