"""Portable checksummed Parquet caches, written in whole-feed shards."""

from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath
from typing import Annotated, Final, Literal, Self

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import Field, NonNegativeInt, PositiveInt, field_validator, model_validator

from avito_ranker.config import FingerprintMode, Settings
from avito_ranker.data import Source, flat_schema, flatten
from avito_ranker.domain import EMBEDDING_DIM, Column, Contract, RankerError, Split, group_ranges
from avito_ranker.features import FeatureArtifacts, FeaturePipeline
from avito_ranker.storage import (
    FeedIndex,
    atomic_directory,
    atomic_file,
    digest,
    exclusive_lock,
    read_json,
    sha256,
    write_json,
)

MANIFEST_NAME = "manifest.json"
FEATURE_IMPLEMENTATION: Final = "avito_ranker.features.v1"
Checksum = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class SourceFile(Contract):
    path: str
    size_bytes: NonNegativeInt
    input_schema: str | None = None
    sha256: Checksum | None = None
    mtime_ns: int | None = None

    @field_validator("path")
    @classmethod
    def relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or not path.parts or ".." in path.parts:
            raise ValueError("expected a relative data path")
        return value


class InputIdentity(Contract):
    mode: FingerprintMode
    source_feeds: PositiveInt
    files: tuple[SourceFile, ...]

    @model_validator(mode="after")
    def verify_mode(self) -> Self:
        paths = {file.path for file in self.files}
        if len(paths) != len(self.files) or not paths:
            raise ValueError("expected distinct source paths")
        for file in self.files:
            strong = file.sha256 is not None and file.mtime_ns is None
            weak = file.mtime_ns is not None and file.sha256 is None
            if not (strong if self.mode is FingerprintMode.CONTENT else weak):
                raise ValueError(f"{file.path}: invalid fields for fingerprint mode {self.mode}")
        return self


class Selection(Contract):
    strategy: Literal["ordered_prefix"] = "ordered_prefix"
    limit: PositiveInt | None
    debug: bool
    seed: NonNegativeInt

    @model_validator(mode="after")
    def match_limit(self) -> Self:
        if self.debug != (self.limit is not None):
            raise ValueError("debug must reflect the presence of a feed limit")
        return self

    @classmethod
    def from_settings(cls, settings: Settings, split: Split) -> Self:
        limit = settings.limits.for_split(split)
        return cls(limit=limit, debug=limit is not None, seed=settings.seed)


class CacheIdentity(Contract):
    format_version: Literal[1] = 1
    feature_implementation: Literal["avito_ranker.features.v1"] = FEATURE_IMPLEMENTATION
    split: Split
    inputs: InputIdentity
    selection: Selection
    feature_sha256: Checksum
    state_sha256: Checksum


class Shard(Contract):
    name: Annotated[str, Field(pattern=r"^part-[0-9]+\.parquet$")]
    rows: PositiveInt
    feeds: PositiveInt
    sha256: Checksum


class CacheManifest(Contract):
    identity: CacheIdentity
    cache_key: Checksum
    complete: Literal[True]
    features: FeatureArtifacts
    feeds: PositiveInt
    rows: PositiveInt
    shards: Annotated[tuple[Shard, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def intact(self) -> Self:
        identity = self.identity
        if self.cache_key != digest(identity):
            raise ValueError("cache key does not match the manifest identity")
        if identity.feature_sha256 != digest(self.features) or identity.state_sha256 != digest(
            self.features.state
        ):
            raise ValueError("feature artifacts or fitted state checksum differs from the manifest")
        if len({shard.name for shard in self.shards}) != len(self.shards):
            raise ValueError("duplicate cache shards")
        expected_feeds = min(
            identity.selection.limit or identity.inputs.source_feeds, identity.inputs.source_feeds
        )
        if expected_feeds != self.feeds or self.feeds != sum(shard.feeds for shard in self.shards):
            raise ValueError("feed counts in cache manifest disagree")
        if self.rows != sum(shard.rows for shard in self.shards) or self.rows < self.feeds:
            raise ValueError("row counts in cache manifest disagree")
        return self


def fingerprint(source: Source, mode: FingerprintMode) -> InputIdentity:
    files = tuple(
        SourceFile(
            path=path.relative_to(source.root).as_posix(),
            size_bytes=path.stat().st_size,
            input_schema=source.schemas.get(path),
            sha256=sha256(path) if mode is FingerprintMode.CONTENT else None,
            mtime_ns=path.stat().st_mtime_ns if mode is FingerprintMode.STAT else None,
        )
        for path in source.files
    )
    return InputIdentity(mode=mode, source_feeds=source.total_feeds, files=files)


class Cache:
    def __init__(self, path: Path, *, verify_files: bool = True):
        self.path = path / MANIFEST_NAME if path.is_dir() else path
        if not self.path.is_file():
            raise RankerError(f"Incomplete or missing cache, expected {self.path}")
        self.manifest = read_json(self.path, CacheManifest)
        self.schema = flat_schema(self.manifest.features.feature_schema, self.split)
        if verify_files:
            for shard in self.manifest.shards:
                file = self.path.parent / shard.name
                if not file.is_file() or sha256(file) != shard.sha256:
                    raise RankerError(f"{self.split} {file}: missing or invalid shard checksum")

    @property
    def split(self) -> Split:
        return self.manifest.identity.split

    def require(self, split: Split, features: FeatureArtifacts | None = None) -> None:
        if self.split is not split:
            raise RankerError(f"{self.path}: expected a {split} cache, found {self.split}")
        if features is not None and self.manifest.features != features:
            raise RankerError(f"{self.path}: incompatible feature configuration, schema or fitted state")

    def tables(self, index: FeedIndex | None = None) -> Iterator[tuple[Path, pa.Table]]:
        for shard in self.manifest.shards:
            path = self.path.parent / shard.name
            with pq.ParquetFile(path) as file:
                if file.schema_arrow != self.schema or file.metadata.num_rows != shard.rows:
                    raise RankerError(f"{self.split} {path}: unexpected feature shard schema or row count")
                table = file.read(use_threads=False)
            if any(column.null_count for column in table.columns):
                raise RankerError(f"{self.split} {path}: null in feature shard")
            ids = table[Column.FEED_ID].to_numpy()
            groups = [int(ids[start]) for start, _ in group_ranges(ids)]
            if len(groups) != shard.feeds or len(set(groups)) != len(groups):
                raise RankerError(f"{self.split} {path}: groups are not contiguous or count does not match")
            if index is not None:
                index.add(groups, self.split, path)
            yield path, table


def prepare_cache(
    settings: Settings,
    source: Source,
    features: FeatureArtifacts,
    report: Callable[[str], None],
) -> Cache:
    signature = source.stat_signature()
    report(f"{source.split}: reading {settings.fingerprint_mode} fingerprints")
    identity = CacheIdentity(
        split=source.split,
        inputs=fingerprint(source, settings.fingerprint_mode),
        selection=Selection.from_settings(settings, source.split),
        feature_sha256=digest(features),
        state_sha256=digest(features.state),
    )
    if signature != source.stat_signature():
        raise RankerError(f"{source.split}: input files changed while fingerprinting")
    cache_key = digest(identity)
    destination = settings.cache_dir / source.split / cache_key
    with exclusive_lock(destination.parent / ".locks" / f"{cache_key}.lock"):
        if destination.exists():
            cache = Cache(destination)
            if cache.manifest.identity != identity:
                raise RankerError(f"{destination}: cache identity mismatch")
            cache.require(source.split, features)
            if signature != source.stat_signature():
                raise RankerError(f"{source.split}: input files changed while checking cache")
            report(f"{source.split}: reusing {cache.path}")
            return cache
        pipeline = FeaturePipeline(features, settings.resources.similarity_rows)
        with atomic_directory(destination) as staging:
            shards = tuple(_write_shards(staging, source, pipeline, settings, report))
            manifest = CacheManifest(
                identity=identity,
                cache_key=cache_key,
                complete=True,
                features=features,
                feeds=sum(shard.feeds for shard in shards),
                rows=sum(shard.rows for shard in shards),
                shards=shards,
            )
            if signature != source.stat_signature():
                raise RankerError(f"{source.split}: input files changed while preparing features")
            write_json(staging / MANIFEST_NAME, manifest)
        report(f"{source.split}: {manifest.feeds:,} feeds, {manifest.rows:,} candidates → {destination}")
        return Cache(destination, verify_files=False)


def _write_shards(
    staging: Path,
    source: Source,
    pipeline: FeaturePipeline,
    settings: Settings,
    report: Callable[[str], None],
) -> Iterator[Shard]:
    resources = settings.resources
    schema = flat_schema(pipeline.artifacts.feature_schema, source.split)
    batches: list[pa.RecordBatch] = []
    rows = 0
    shard_number = 0

    def write() -> Shard:
        path = staging / f"part-{shard_number:06}.parquet"
        table = pa.Table.from_batches(batches, schema=schema)
        with atomic_file(path) as temporary:
            pq.write_table(table, temporary, compression="zstd", row_group_size=rows)
        if shard_number % 20 == 0:
            report(f"{source.split}: wrote feature shard {path.name}")
        return Shard(name=path.name, rows=rows, feeds=len(batches), sha256=sha256(path))

    for path, feed in source.feeds(resources.read_batch_feeds, settings.limits.for_split(source.split)):
        length = len(feed.item_id)
        if batches and (len(batches) >= resources.shard_feeds or rows + length > resources.shard_rows):
            yield write()
            batches.clear()
            rows = 0
            shard_number += 1
        try:
            items = source.store.take(feed.item_id__embedding_idx)
            history = (
                source.store.take(feed.history__item_id__embedding_idx, Column.HISTORY_INDEX)
                if pipeline.needs_history_vectors
                else np.empty((0, EMBEDDING_DIM), dtype=np.float32)
            )
            batches.append(flatten(pipeline.transform(feed, items, history), schema))
        except (ValueError, pa.ArrowException) as error:
            raise RankerError(f"{source.split} {path}, feed_id={feed.feed_id}: {error}") from error
        rows += length
    if batches:
        yield write()
