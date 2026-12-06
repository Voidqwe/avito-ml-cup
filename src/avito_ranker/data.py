"""Competition input adapters and whole-feed Parquet batches."""

import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ConfigDict, field_validator

from avito_ranker.domain import (
    BASE_COLUMNS,
    BIN_FEATURES,
    CANDIDATE_COLUMNS,
    EMBEDDING_DIM,
    FLAT_METADATA,
    HISTORY_COLUMNS,
    INT32_MAX,
    INT32_MIN,
    MISSING_INDEX,
    SCALAR_COLUMNS,
    Column,
    Contract,
    DType,
    FeatureBatch,
    FeatureSchema,
    Feed,
    FloatVector,
    RankerError,
    Split,
)
from avito_ranker.storage import FeedIndex, read_json

IMPRESSIONS = "impressions"
DATA_MEMMAP = Path("item_embeddings/data.memmap")
DATA_META = Path("item_embeddings/data.meta")
SAMPLE_NAME = "sample_submission.parquet"


class EmbeddingMeta(Contract):
    model_config = ConfigDict(strict=True)
    dtype: str
    shape: tuple[int, int]
    order: Literal["C"]

    @field_validator("shape")
    @classmethod
    def validate_shape(cls, shape: tuple[int, int]) -> tuple[int, int]:
        if shape[0] < 0 or shape[1] != EMBEDDING_DIM:
            raise ValueError(f"expected embedding shape (N, {EMBEDDING_DIM}) with N >= 0")
        return shape

    @field_validator("dtype")
    @classmethod
    def int8_only(cls, dtype: str) -> str:
        try:
            valid = np.dtype(dtype) == np.dtype(np.int8)
        except TypeError:
            valid = False
        if not valid:
            raise ValueError("embeddings must use int8")
        return dtype


class EmbeddingStore:
    def __init__(self, directory: Path):
        self.path = directory / DATA_MEMMAP
        self.metadata_path = directory / DATA_META
        self.meta = read_json(self.metadata_path, EmbeddingMeta)
        self.rows = self.meta.shape[0]
        expected = self.rows * EMBEDDING_DIM * np.dtype(np.int8).itemsize
        actual = self.path.stat().st_size
        if actual != expected:
            raise RankerError(f"{self.path}: expected {expected} embedding bytes, found {actual}")
        self._vectors: np.memmap | None = None

    def validate(self, indices: Sequence[int], column: Column) -> None:
        invalid = next((index for index in indices if index < MISSING_INDEX or index >= self.rows), None)
        if invalid is not None:
            raise RankerError(f"{column}: {self.path} index {invalid} outside -1 or [0, {self.rows})")

    def take(self, indices: Sequence[int], column: Column = Column.ITEM_INDEX) -> FloatVector:
        self.validate(indices, column)
        keys = np.asarray(indices, dtype=np.int64)
        result = np.zeros((len(keys), EMBEDDING_DIM), dtype=np.float32)
        available = keys != MISSING_INDEX
        if available.any():
            if self._vectors is None:
                self._vectors = np.memmap(
                    self.path, mode="r", dtype=np.int8, shape=self.meta.shape, order="C"
                )
            result[available] = self._vectors[keys[available]].astype(np.float32)
        return result


def _paths(root: Path, split: Split) -> list[Path]:
    return sorted(path for path in (root / split / IMPRESSIONS).glob("part-*.parquet") if path.is_file())


def sample_path(root: Path) -> Path:
    return root / SAMPLE_NAME


def require_inputs(root: Path, splits: Sequence[Split], *, sample: bool = False) -> None:
    missing = []
    for split in splits:
        directory = root / split
        if not _paths(root, split):
            missing.append(directory / IMPRESSIONS / "part-*.parquet")
        missing.extend(
            directory / path for path in (DATA_MEMMAP, DATA_META) if not (directory / path).is_file()
        )
    if sample and not sample_path(root).is_file():
        missing.append(sample_path(root))
    if missing:
        raise RankerError("Missing competition inputs:\n" + "\n".join(f"  {path}" for path in missing))


def input_columns(split: Split) -> tuple[str, ...]:
    columns = (*BASE_COLUMNS, Column.TARGET) if split.labeled else BASE_COLUMNS
    return (*columns, Column.POS) if split is Split.TRAIN else columns


def _check_input_schema(schema: pa.Schema, path: Path, split: Split) -> None:
    if len(set(schema.names)) != len(schema.names):
        raise RankerError(f"{split} {path}: duplicate Parquet column names")
    for column in (Column.TARGET, Column.POS):
        if column in schema.names and column not in input_columns(split):
            raise RankerError(f"{split} {path}, {column}: unexpected column for this split")
    for name in input_columns(split):
        if name not in schema.names:
            raise RankerError(f"{split} {path}, {name}: missing column")
        kind = schema.field(name).type
        if name not in SCALAR_COLUMNS:
            if not (
                pa.types.is_list(kind) or pa.types.is_large_list(kind) or pa.types.is_fixed_size_list(kind)
            ):
                raise RankerError(f"{split} {path}, {name}: expected a list, found {kind}")
            if (
                name == Column.USER_EMBEDDING
                and pa.types.is_fixed_size_list(kind)
                and kind.list_size != EMBEDDING_DIM
            ):
                raise RankerError(f"{split} {path}, {name}: expected {EMBEDDING_DIM} components")
            kind = kind.value_type
        numeric = name in (*BIN_FEATURES, Column.USER_EMBEDDING)
        valid = pa.types.is_integer(kind) or (numeric and pa.types.is_floating(kind))
        valid = valid or (name == Column.TARGET and pa.types.is_boolean(kind))
        valid = valid or (name in (*BIN_FEATURES, *HISTORY_COLUMNS) and pa.types.is_null(kind))
        if not valid:
            raise RankerError(f"{split} {path}, {name}: unexpected scalar type {kind}")


class Source:
    def __init__(self, root: Path, split: Split, *, prefix_limit: int | None = None):
        require_inputs(root, (split,))
        self.root = root
        self.split = split
        self.paths: list[Path] = []
        self.store = EmbeddingStore(root / split)
        self.schemas: dict[Path, str] = {}
        self.total_feeds = 0
        for path in _paths(root, split):
            try:
                with pq.ParquetFile(path) as file:
                    _check_input_schema(file.schema_arrow, path, split)
                    self.schemas[path] = str(file.schema_arrow)
                    self.total_feeds += file.metadata.num_rows
            except pa.ArrowException as error:
                raise RankerError(f"{split} {path}: {error}") from error
            self.paths.append(path)
            if prefix_limit is not None and self.total_feeds >= prefix_limit:
                break
        if not self.total_feeds:
            raise RankerError(f"{split} {root / split / IMPRESSIONS}: no feeds")

    @property
    def files(self) -> tuple[Path, ...]:
        return (*self.paths, self.store.metadata_path, self.store.path)

    def stat_signature(self) -> tuple[tuple[int, ...], ...]:
        return tuple(
            (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
            for stat in (path.stat() for path in self.files)
        )

    def check_feed_ids(self, index: FeedIndex, batch_rows: int) -> None:
        for path in self.paths:
            with pq.ParquetFile(path) as file:
                for batch in file.iter_batches(
                    batch_size=batch_rows, columns=[Column.FEED_ID], use_threads=False
                ):
                    ids = batch.column(0).to_pylist()
                    if any(feed_id is None or not INT32_MIN <= feed_id <= INT32_MAX for feed_id in ids):
                        raise RankerError(
                            f"{self.split} {path}, {Column.FEED_ID}: expected a non-null int32 key"
                        )
                    index.add(ids, self.split, path)

    def feeds(self, batch_feeds: int, limit: int | None = None) -> Iterator[tuple[Path, Feed]]:
        emitted = 0
        batch_size = min(batch_feeds, limit) if limit is not None else batch_feeds
        for path in self.paths:
            try:
                with pq.ParquetFile(path) as file:
                    for batch in file.iter_batches(
                        batch_size=batch_size, columns=list(input_columns(self.split)), use_threads=False
                    ):
                        chunk = (
                            batch if limit is None else batch.slice(0, min(batch.num_rows, limit - emitted))
                        )
                        for row in chunk.to_pylist():
                            yield path, self._feed(row, path)
                            emitted += 1
                        if limit is not None and emitted >= limit:
                            return
            except pa.ArrowException as error:
                raise RankerError(f"{self.split} {path}: {error}") from error

    def _feed(self, row: dict[str, object], path: Path) -> Feed:
        arrays = (*CANDIDATE_COLUMNS, *HISTORY_COLUMNS, Column.USER_EMBEDDING, Column.TARGET, Column.POS)
        labels = row.get(Column.TARGET)
        if isinstance(labels, list):
            row[Column.TARGET] = [int(value) if isinstance(value, bool) else value for value in labels]
        values = {
            name: tuple(value) if name in arrays and isinstance(value, list) else value
            for name, value in row.items()
        }
        try:
            feed = Feed.model_validate(values)
            for column in (Column.TARGET, Column.POS):
                if column in input_columns(self.split) and values.get(column) is None:
                    raise RankerError(f"{column}: unexpected null array")
            self.store.validate(feed.item_id__embedding_idx, Column.ITEM_INDEX)
            self.store.validate(feed.history__item_id__embedding_idx, Column.HISTORY_INDEX)
        except ValueError as error:
            raise RankerError(f"{self.split} {path}, feed_id={row.get(Column.FEED_ID)}: {error}") from error
        return feed


def validate_source_keys(sources: Sequence[Source], connection: sqlite3.Connection, batch_rows: int) -> None:
    index = FeedIndex(connection)
    for source in sources:
        source.check_feed_ids(index, batch_rows)


def flat_schema(schema: FeatureSchema, split: Split) -> pa.Schema:
    arrow_types = {DType.FLOAT32: pa.float32(), DType.INT64: pa.int64(), DType.STRING: pa.string()}
    fields = [
        pa.field(Column.FEED_ID, pa.int32(), nullable=False),
        pa.field(Column.ITEM_ID, pa.int32(), nullable=False),
        pa.field(Column.TIMESTAMP, pa.int64(), nullable=False),
        pa.field(Column.HISTORY_LENGTH, pa.int16(), nullable=False),
    ]
    if split.labeled:
        fields.append(pa.field(Column.TARGET, pa.int8(), nullable=False))
    fields.extend(pa.field(spec.name, arrow_types[spec.dtype], nullable=False) for spec in schema.columns)
    return pa.schema(fields)


def flatten(batch: FeatureBatch, schema: pa.Schema) -> pa.RecordBatch:
    feed = batch.feed
    rows = len(feed.item_id)
    values = {
        Column.FEED_ID: np.full(rows, feed.feed_id, dtype=np.int32),
        Column.ITEM_ID: feed.item_id,
        Column.TIMESTAMP: np.full(rows, feed.timestamp, dtype=np.int64),
        Column.HISTORY_LENGTH: np.full(rows, len(feed.history__item_id), dtype=np.int16),
        **batch.values,
    }
    if feed.target is not None:
        values[Column.TARGET] = feed.target
    return pa.RecordBatch.from_arrays(
        [pa.array(values[field.name], type=field.type, from_pandas=False) for field in schema], schema=schema
    )


def validate_feature_names(schema: FeatureSchema) -> None:
    reserved = {
        *FLAT_METADATA,
        Column.TARGET,
        Column.POS,
        Column.SCORE,
        Column.USER_ID,
        Column.ITEM_INDEX,
        Column.USER_EMBEDDING,
        *HISTORY_COLUMNS,
    }
    if reserved.intersection(schema.names):
        raise RankerError("model features include reserved metadata, keys or labels")
