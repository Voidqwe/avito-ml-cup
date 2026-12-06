"""Composable per-feed feature strategies and their stable schema."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from enum import StrEnum
from typing import Self

import numpy as np
from pydantic import ConfigDict, Field, model_validator

from avito_ranker.config import FeatureConfig
from avito_ranker.domain import (
    BIN_FEATURES,
    EMBEDDING_DIM,
    EMBEDDING_NORM_EPSILON,
    FLOAT32_MAX,
    MISSING_INDEX,
    Column,
    Contract,
    DType,
    FeatureBatch,
    FeatureGroup,
    FeatureSchema,
    FeatureSpec,
    FeatureState,
    FeatureValues,
    Feed,
    FloatVector,
    IntVector,
    Mask,
    RankerError,
)

DOT = "embedding_dot"
COSINE = "embedding_cosine"
EMBEDDING_MISSING = "embedding_missing"
COSINE_AVAILABLE = "embedding_cosine_available"
USER_NORM = "user_embedding_norm"
ITEM_NORM = "item_embedding_norm"
USER_ZERO = "user_embedding_zero_norm"
ITEM_ZERO = "item_embedding_zero_norm"
CATEGORY_KNOWN = "candidate_category_known"
CATEGORY_UNIQUE_COUNT = "history_category_unique_count"
CATEGORY_UNIQUE_SHARE = "history_category_unique_share"
CATEGORY_UNIQUE_AVAILABLE = "history_category_unique_available"
CATEGORY_SEEN = "history_category_seen"
CATEGORY_FIRST = "history_category_first_index"
CATEGORY_LATEST = "history_category_latest_match"
CATEGORY_TREND = "history_category_share_trend"
ITEM_SEEN = "history_item_seen"
ITEM_COUNT = "history_item_count"
ITEM_FIRST = "history_item_first_index"
LAST_TYPE = "history_item_last_event_type"
LAST_SOURCE = "history_item_last_event_source"
ITEM_UNIQUE_TYPES = "history_item_unique_type_count"
WEIGHTED_COSINE = "history_cosine_weighted_all"
WEIGHTED_AVAILABLE = "history_cosine_weighted_available_all"
FEED_CATEGORY_COUNT = "feed_category_count"
FEED_CATEGORY_SHARE = "feed_category_share"

CONTEXT_NAMES = (
    "history_length",
    "history_unique_items",
    "history_unique_categories",
    "history_repeat_share",
    "history_unknown_category_share",
    "history_unknown_item_share",
    "history_valid_embeddings",
    "history_valid_embedding_share",
    "history_empty",
    "feed_candidates",
)


class EventBucket(StrEnum):
    NO_MATCH = "NO_MATCH"
    MISSING = "MISSING"
    UNSEEN = "UNSEEN"


class Similarity(StrEnum):
    PROFILE = "cosine_profile"
    MEAN = "cosine_mean"
    MAX = "cosine_max"
    TOP3 = "cosine_top3"
    EVENTS = "valid_events"
    UNIQUE = "valid_unique_items"
    PAIR_AVAILABLE = "cosine_pair_available"
    PROFILE_AVAILABLE = "cosine_profile_available"
    TOP3_AVAILABLE = "cosine_top3_available"

    def feature(self, window: str) -> str:
        return f"history_{self.value}_{window}"


class FeatureContext(Contract):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    feed: Feed
    config: FeatureConfig
    known_types: frozenset[int]
    known_sources: frozenset[int]
    items: FloatVector
    user: FloatVector
    item_unit: FloatVector
    user_unit: FloatVector
    item_norm: FloatVector
    user_norm: float
    history_unit: FloatVector
    history_valid: Mask
    candidate_categories: IntVector
    values: dict[str, FeatureValues] = Field(default_factory=dict)
    similarity_rows: int

    @property
    def size(self) -> int:
        return len(self.feed.item_id)

    @property
    def length(self) -> int:
        return len(self.feed.history__item_id)

    @property
    def candidate_valid(self) -> Mask:
        return self.item_norm > EMBEDDING_NORM_EPSILON


class FeatureBlock(Contract):
    columns: tuple[FeatureSpec, ...]
    calculate: Callable[[FeatureContext], dict[str, FeatureValues]]


def _float(values: object) -> FloatVector:
    return np.asarray(values, dtype=np.float32)


def _fill(value: float, size: int) -> FloatVector:
    return np.full(size, value, dtype=np.float32)


def _normalize(vectors: FloatVector) -> tuple[FloatVector, FloatVector]:
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    normalized = np.zeros_like(vectors)
    valid = norms > EMBEDDING_NORM_EPSILON
    normalized[valid] = vectors[valid] / norms[valid, None]
    # Norms are used to report magnitude and distinguish an actual zero vector.
    return normalized, _float(np.minimum(norms, FLOAT32_MAX))


def _weights(positions: IntVector, half_life: float) -> FloatVector:
    with np.errstate(over="ignore", under="ignore"):
        return _float(np.exp2(-positions.astype(np.float64) / half_life))


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _base(ctx: FeatureContext) -> dict[str, FeatureValues]:
    missing = np.asarray(ctx.feed.item_id__embedding_idx) == MISSING_INDEX
    return {
        **{name: _float(getattr(ctx.feed, name)) for name in BIN_FEATURES},
        Column.CATEGORY_ID: ctx.candidate_categories,
        DOT: np.einsum("ij,j->i", ctx.items, ctx.user, dtype=np.float32),
        COSINE: _float(np.clip(np.einsum("ij,j->i", ctx.item_unit, ctx.user_unit), -1, 1)),
        EMBEDDING_MISSING: _float(missing),
    }


def _missing(name: str) -> str:
    return f"{name}_missing"


def _quality(ctx: FeatureContext) -> dict[str, FeatureValues]:
    user_valid = ctx.user_norm > EMBEDDING_NORM_EPSILON
    return {
        **{_missing(name): _float(np.isnan(ctx.values[name])) for name in BIN_FEATURES},
        USER_NORM: _fill(ctx.user_norm, ctx.size),
        ITEM_NORM: ctx.item_norm,
        USER_ZERO: _fill(float(not user_valid), ctx.size),
        ITEM_ZERO: _float(~ctx.candidate_valid & (ctx.values[EMBEDDING_MISSING] == 0)),
        COSINE_AVAILABLE: _float(ctx.candidate_valid & user_valid),
    }


def _windows(config: FeatureConfig) -> tuple[tuple[str, int | None], ...]:
    return (
        (str(config.short_window), config.short_window),
        (str(config.recent_window), config.recent_window),
        ("all", None),
    )


_CATEGORY_WINDOW_STATS = ("count", "share", "weighted_share", "available")


def _category_window(stat: str, window: str) -> str:
    return f"history_category_{stat}_{window}"


def _positions(identifiers: Iterable[int]) -> dict[int, list[int]]:
    result: dict[int, list[int]] = {}
    for index, identifier in enumerate(identifiers):
        if identifier > 0:
            result.setdefault(identifier, []).append(index)
    return result


def _per_candidate(ids: Iterable[int], values: dict[int, float], default: float = 0) -> FloatVector:
    return np.fromiter((values.get(identifier, default) for identifier in ids), dtype=np.float32)


def _category_history(ctx: FeatureContext) -> dict[str, FeatureValues]:
    categories = ctx.feed.category_id
    history = ctx.feed.history__category_id
    items = ctx.feed.history__item_id
    positions = _positions(history)
    weights = _weights(np.arange(ctx.length, dtype=np.int64), ctx.config.half_life_events)
    total_unique = len(set(items) - {0})
    unique = {
        category: float(len({items[index] for index in indices} - {0}))
        for category, indices in positions.items()
    }
    first = _per_candidate(
        categories, {category: float(indices[0]) for category, indices in positions.items()}, -1
    )
    result: dict[str, FeatureValues] = {
        CATEGORY_KNOWN: _float(ctx.candidate_categories > 0),
        CATEGORY_UNIQUE_COUNT: _per_candidate(categories, unique),
        CATEGORY_UNIQUE_SHARE: _per_candidate(
            categories, {key: _ratio(count, total_unique) for key, count in unique.items()}
        ),
        CATEGORY_UNIQUE_AVAILABLE: _fill(float(total_unique > 0), ctx.size),
        CATEGORY_SEEN: _float(first >= 0),
        CATEGORY_FIRST: first,
        CATEGORY_LATEST: _float(
            (ctx.candidate_categories > 0) & (ctx.candidate_categories == (history[0] if history else 0))
        ),
    }
    for name, limit in _windows(ctx.config):
        length = len(history[:limit])
        counts = {
            category: float(count) for category, count in Counter(history[:limit]).items() if category > 0
        }
        total_weight = float(weights[:length].sum(dtype=np.float64))
        weighted = {
            category: _ratio(sum(float(weights[index]) for index in indices if index < length), total_weight)
            for category, indices in positions.items()
        }
        result[_category_window("count", name)] = _per_candidate(categories, counts)
        result[_category_window("share", name)] = _per_candidate(
            categories, {category: _ratio(count, length) for category, count in counts.items()}
        )
        result[_category_window("weighted_share", name)] = _per_candidate(categories, weighted)
        result[_category_window("available", name)] = _fill(float(length > 0), ctx.size)
    short = _category_window("share", str(ctx.config.short_window))
    result[CATEGORY_TREND] = _float(result[short]) - _float(result[_category_window("share", "all")])
    return result


def _bucket(code: int, known: frozenset[int]) -> str:
    if code == 0:
        return EventBucket.MISSING
    return str(code) if code in known else EventBucket.UNSEEN


def _item_history(ctx: FeatureContext) -> dict[str, FeatureValues]:
    items = ctx.feed.item_id
    positions = _positions(ctx.feed.history__item_id)
    types = ctx.feed.history__event_type
    sources = ctx.feed.history__event_source
    first = {item: float(indices[0]) for item, indices in positions.items()}

    def last_codes(codes: tuple[int, ...], known: frozenset[int]) -> NDArrayString:
        by_item = {item: _bucket(codes[indices[0]], known) for item, indices in positions.items()}
        return np.asarray([by_item.get(item, EventBucket.NO_MATCH) for item in items], dtype=np.str_)

    return {
        ITEM_SEEN: _float([item in positions for item in items]),
        ITEM_COUNT: _per_candidate(items, {item: float(len(indices)) for item, indices in positions.items()}),
        ITEM_FIRST: _per_candidate(items, first, -1),
        LAST_TYPE: last_codes(types, ctx.known_types),
        LAST_SOURCE: last_codes(sources, ctx.known_sources),
        ITEM_UNIQUE_TYPES: _per_candidate(
            items,
            {
                item: float(len({types[index] for index in indices} - {0}))
                for item, indices in positions.items()
            },
        ),
    }


NDArrayString = np.ndarray[tuple[int], np.dtype[np.str_]]


def _event_name(kind: str, bucket: str, stat: str, window: str) -> str:
    return f"history_{kind}_{bucket.lower()}_{stat}_{window}"


def _event_windows(
    config: FeatureConfig, types: tuple[int, ...], sources: tuple[int, ...]
) -> Iterator[tuple[str, tuple[int, ...], str, int | None]]:
    yield "type", types, str(config.recent_window), config.recent_window
    yield "type", types, "all", None
    yield "source", sources, "all", None


def _buckets(vocabulary: Iterable[int]) -> tuple[str, ...]:
    return (*(str(code) for code in vocabulary), EventBucket.MISSING, EventBucket.UNSEEN)


def _events(ctx: FeatureContext) -> dict[str, FeatureValues]:
    result: dict[str, FeatureValues] = {}
    codes = {"type": ctx.feed.history__event_type, "source": ctx.feed.history__event_source}
    for kind, vocabulary, window, limit in _event_windows(
        ctx.config, tuple(sorted(ctx.known_types)), tuple(sorted(ctx.known_sources))
    ):
        known = ctx.known_types if kind == "type" else ctx.known_sources
        categories = ctx.feed.history__category_id[:limit]
        counts = Counter(
            (category, _bucket(code, known))
            for category, code in zip(categories, codes[kind][:limit], strict=True)
            if category > 0
        )
        for bucket in _buckets(vocabulary):
            count = _float([counts.get((category, bucket), 0) for category in ctx.feed.category_id])
            result[_event_name(kind, bucket, "count", window)] = count
            result[_event_name(kind, bucket, "share", window)] = (
                _float(count / len(categories)) if categories else count
            )
    return result


def _profile_cosine(items: FloatVector, profile: FloatVector) -> tuple[FloatVector, bool]:
    unit, norm = _normalize(profile[None, :])
    cosine = np.einsum("ij,j->i", items, unit[0])
    return _float(np.clip(cosine, -1, 1)), bool(norm[0] > EMBEDDING_NORM_EPSILON)


def _history_similarities(ctx: FeatureContext) -> dict[str, FeatureValues]:
    result: dict[str, FeatureValues] = {}
    for window, limit in _windows(ctx.config)[1:]:
        indices = np.flatnonzero(ctx.history_valid[:limit])
        vectors = ctx.history_unit[indices]
        distinct: dict[int, int] = {}
        for column, index in enumerate(indices):
            item = ctx.feed.history__item_id[index]
            if item > 0:
                distinct.setdefault(item, column)
        unique_columns = list(distinct.values())
        mean = _fill(0, ctx.size)
        maximum = _fill(0, ctx.size)
        top_three = _fill(0, ctx.size)
        profile = (
            vectors.mean(axis=0, dtype=np.float64).astype(np.float32)
            if len(indices)
            else _fill(0, EMBEDDING_DIM)
        )
        profile_cosine, profile_valid = _profile_cosine(ctx.item_unit, profile)
        if len(indices):
            for start in range(0, ctx.size, ctx.similarity_rows):
                rows = slice(start, min(start + ctx.similarity_rows, ctx.size))
                items = ctx.item_unit[rows]
                if start and len(items) < ctx.similarity_rows:
                    items = np.pad(items, ((0, ctx.similarity_rows - len(items)), (0, 0)))
                similarities = np.clip(items @ vectors.T, -1, 1)[: rows.stop - start]
                mean[rows] = similarities.mean(axis=1, dtype=np.float64)
                maximum[rows] = similarities.max(axis=1)
                if unique_columns:
                    distinct_similarities = similarities[:, unique_columns]
                    cutoff = max(0, len(unique_columns) - 3)
                    top = np.partition(distinct_similarities, cutoff, axis=1)[:, cutoff:]
                    top_three[rows] = top.mean(axis=1, dtype=np.float64)
        stats = {
            Similarity.PROFILE: profile_cosine,
            Similarity.MEAN: mean,
            Similarity.MAX: maximum,
            Similarity.TOP3: top_three,
            Similarity.EVENTS: _fill(len(indices), ctx.size),
            Similarity.UNIQUE: _fill(len(unique_columns), ctx.size),
            Similarity.PAIR_AVAILABLE: _float(ctx.candidate_valid & bool(len(indices))),
            Similarity.PROFILE_AVAILABLE: _float(ctx.candidate_valid & profile_valid),
            Similarity.TOP3_AVAILABLE: _float(ctx.candidate_valid & bool(unique_columns)),
        }
        result.update({stat.feature(window): values for stat, values in stats.items()})
    indices = np.flatnonzero(ctx.history_valid)
    weighted_profile = _fill(0, EMBEDDING_DIM)
    if len(indices):
        # Scaling every weight by the same factor keeps the mean and avoids a zero denominator.
        weights = _weights(indices - indices[0], ctx.config.half_life_events)
        weighted_profile = _float(
            np.average(ctx.history_unit[indices], axis=0, weights=weights.astype(np.float64))
        )
    cosine, valid = _profile_cosine(ctx.item_unit, weighted_profile)
    result[WEIGHTED_COSINE] = cosine
    result[WEIGHTED_AVAILABLE] = _float(ctx.candidate_valid & valid)
    return result


_RELATIVE_INPUTS = (*BIN_FEATURES, COSINE, Similarity.MAX.feature("all"))


def _relative_pair(values: FloatVector, valid: Mask) -> tuple[FloatVector, FloatVector]:
    percentile = np.zeros_like(values)
    deviation = np.zeros_like(values)
    if valid.any():
        unique, inverse, counts = np.unique(values[valid], return_inverse=True, return_counts=True)
        amount = int(counts.sum())
        if amount > 1:
            percentile[valid] = ((np.cumsum(counts) - (counts + 1) / 2) / (amount - 1))[inverse]
        mean = np.dot(unique.astype(np.float64), counts) / amount
        deviation[valid] = np.clip(values[valid].astype(np.float64) - mean, -FLOAT32_MAX, FLOAT32_MAX)
    return percentile, deviation


def _relative(ctx: FeatureContext) -> dict[str, FeatureValues]:
    masks = {
        COSINE: COSINE_AVAILABLE,
        Similarity.MAX.feature("all"): Similarity.PAIR_AVAILABLE.feature("all"),
    }
    result: dict[str, FeatureValues] = {}
    for name in _RELATIVE_INPUTS:
        values = _float(ctx.values[name])
        valid = ctx.values[masks[name]] == 1 if name in masks else np.isfinite(values)
        result[f"{name}_percentile"], result[f"{name}_deviation"] = _relative_pair(values, valid)
    counts = Counter(category for category in ctx.feed.category_id if category > 0)
    count = _float([counts.get(category, 0) for category in ctx.feed.category_id])
    result[FEED_CATEGORY_COUNT] = count
    result[FEED_CATEGORY_SHARE] = _float(count / ctx.size)
    return result


def _context(ctx: FeatureContext) -> dict[str, FeatureValues]:
    items = ctx.feed.history__item_id
    categories = ctx.feed.history__category_id
    known_events = len(items) - items.count(0)
    unique_items = len(set(items) - {0})
    valid_vectors = int(ctx.history_valid.sum())
    values = (
        ctx.length,
        unique_items,
        len(set(categories) - {0}),
        _ratio(known_events - unique_items, known_events),
        _ratio(categories.count(0), ctx.length),
        _ratio(items.count(0), ctx.length),
        valid_vectors,
        _ratio(valid_vectors, ctx.length),
        float(ctx.length == 0),
        ctx.size,
    )
    return {name: _fill(value, ctx.size) for name, value in zip(CONTEXT_NAMES, values, strict=True)}


def _blocks(config: FeatureConfig, state: FeatureState) -> tuple[FeatureBlock, ...]:
    categorical = {Column.CATEGORY_ID: DType.INT64, LAST_TYPE: DType.STRING, LAST_SOURCE: DType.STRING}

    def block(
        group: FeatureGroup,
        names: Iterable[str],
        calculate: Callable[[FeatureContext], dict[str, FeatureValues]],
    ) -> FeatureBlock:
        return FeatureBlock(
            columns=tuple(
                FeatureSpec(
                    name=name,
                    dtype=categorical.get(name, DType.FLOAT32),
                    categorical=name in categorical,
                    group=group,
                )
                for name in names
            ),
            calculate=calculate,
        )

    windows = _windows(config)
    return tuple(
        block(group, names, calculate)
        for group, names, calculate in (
            (FeatureGroup.BASE, (*BIN_FEATURES, Column.CATEGORY_ID, DOT, COSINE, EMBEDDING_MISSING), _base),
            (
                FeatureGroup.QUALITY,
                (*map(_missing, BIN_FEATURES), USER_NORM, ITEM_NORM, USER_ZERO, ITEM_ZERO, COSINE_AVAILABLE),
                _quality,
            ),
            (
                FeatureGroup.CATEGORY_HISTORY,
                (
                    CATEGORY_KNOWN,
                    CATEGORY_UNIQUE_COUNT,
                    CATEGORY_UNIQUE_SHARE,
                    CATEGORY_UNIQUE_AVAILABLE,
                    CATEGORY_SEEN,
                    CATEGORY_FIRST,
                    CATEGORY_LATEST,
                    CATEGORY_TREND,
                    *(
                        _category_window(stat, window)
                        for window, _ in windows
                        for stat in _CATEGORY_WINDOW_STATS
                    ),
                ),
                _category_history,
            ),
            (
                FeatureGroup.ITEM_HISTORY,
                (ITEM_SEEN, ITEM_COUNT, ITEM_FIRST, LAST_TYPE, LAST_SOURCE, ITEM_UNIQUE_TYPES),
                _item_history,
            ),
            (
                FeatureGroup.EVENTS,
                (
                    _event_name(kind, bucket, stat, window)
                    for kind, vocabulary, window, _ in _event_windows(
                        config, state.event_types, state.event_sources
                    )
                    for bucket in _buckets(vocabulary)
                    for stat in ("count", "share")
                ),
                _events,
            ),
            (
                FeatureGroup.VECTOR_HISTORY,
                (
                    *(stat.feature(window) for window, _ in windows[1:] for stat in Similarity),
                    WEIGHTED_COSINE,
                    WEIGHTED_AVAILABLE,
                ),
                _history_similarities,
            ),
            (
                FeatureGroup.RELATIVE,
                (
                    *(f"{name}_{stat}" for name in _RELATIVE_INPUTS for stat in ("percentile", "deviation")),
                    FEED_CATEGORY_COUNT,
                    FEED_CATEGORY_SHARE,
                ),
                _relative,
            ),
            (FeatureGroup.CONTEXT, CONTEXT_NAMES, _context),
        )
        if group in config.groups
    )


class FeatureArtifacts(Contract):
    config: FeatureConfig
    state: FeatureState
    feature_schema: FeatureSchema

    @classmethod
    def create(cls, config: FeatureConfig, state: FeatureState) -> Self:
        columns = tuple(column for block in _blocks(config, state) for column in block.columns)
        return cls(config=config, state=state, feature_schema=FeatureSchema(columns=columns))

    @model_validator(mode="after")
    def matches_implementation(self) -> Self:
        columns = tuple(column for block in _blocks(self.config, self.state) for column in block.columns)
        if self.feature_schema.columns != columns:
            raise ValueError("saved feature schema differs from the configured implementation")
        return self


def fit_state(config: FeatureConfig, training: Iterable[Feed]) -> FeatureState:
    if not {FeatureGroup.EVENTS, FeatureGroup.ITEM_HISTORY}.intersection(config.groups):
        return FeatureState()
    types: set[int] = set()
    sources: set[int] = set()
    for feed in training:
        types.update(feed.history__event_type)
        sources.update(feed.history__event_source)
    return FeatureState(event_types=tuple(sorted(types - {0})), event_sources=tuple(sorted(sources - {0})))


class FeaturePipeline:
    def __init__(self, artifacts: FeatureArtifacts, similarity_rows: int):
        self.artifacts = artifacts
        self.blocks = _blocks(artifacts.config, artifacts.state)
        self.known_types = frozenset(artifacts.state.event_types)
        self.known_sources = frozenset(artifacts.state.event_sources)
        self.similarity_rows = similarity_rows

    @property
    def needs_history_vectors(self) -> bool:
        return bool(
            {FeatureGroup.VECTOR_HISTORY, FeatureGroup.CONTEXT}.intersection(self.artifacts.config.groups)
        )

    def transform(self, feed: Feed, items: FloatVector, history: FloatVector) -> FeatureBatch:
        if items.shape != (len(feed.item_id), EMBEDDING_DIM) or (
            self.needs_history_vectors and history.shape != (len(feed.history__item_id), EMBEDDING_DIM)
        ):
            raise RankerError(f"feed_id={feed.feed_id}: embedding array shape does not match the feed")
        user = _float(feed.user_embedding)
        user_unit, user_norm = _normalize(user[None, :])
        item_unit, item_norm = _normalize(items)
        history_unit, history_norm = _normalize(history)
        ctx = FeatureContext(
            feed=feed,
            config=self.artifacts.config,
            known_types=self.known_types,
            known_sources=self.known_sources,
            items=items,
            user=user,
            item_unit=item_unit,
            user_unit=user_unit[0],
            item_norm=item_norm,
            user_norm=float(user_norm[0]),
            history_unit=history_unit,
            history_valid=history_norm > EMBEDDING_NORM_EPSILON,
            candidate_categories=np.asarray(feed.category_id, dtype=np.int64),
            similarity_rows=self.similarity_rows,
        )
        for block in self.blocks:
            ctx.values.update(block.calculate(ctx))
        for column in self.artifacts.feature_schema.columns:
            values = ctx.values[column.name]
            if column.dtype is DType.FLOAT32:
                valid = np.isfinite(values) if column.name not in BIN_FEATURES else ~np.isinf(values)
                if not valid.all():
                    raise RankerError(f"feed_id={feed.feed_id}, {column.name}: nonfinite feature")
        return FeatureBatch(feed=feed, values=ctx.values)
