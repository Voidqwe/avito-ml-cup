"""Shared data and feature contracts."""

from collections.abc import Iterator
from enum import StrEnum
from typing import Annotated, Final, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EMBEDDING_DIM: Final = 128
MAX_HISTORY: Final = 256
MISSING_INDEX: Final = -1
EMBEDDING_NORM_EPSILON: Final = 1e-12
FEATURE_CONTRACT_VERSION: Final = 1
FLOAT32_MAX: Final = float(np.finfo(np.float32).max)
INT32_MIN: Final = -(2**31)
INT32_MAX: Final = 2**31 - 1

FloatVector = NDArray[np.float32]
IntVector = NDArray[np.int64]
Mask = NDArray[np.bool_]
FeatureValues = FloatVector | IntVector | NDArray[np.str_]


class RankerError(ValueError):
    """Invalid data, artifact or pipeline request."""


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Split(StrEnum):
    TRAIN = "train"
    VAL = "val"
    TEST = "test"

    @property
    def labeled(self) -> bool:
        return self is not Split.TEST


class Device(StrEnum):
    CPU = "CPU"
    GPU = "GPU"


class Stage(StrEnum):
    INSPECT = "inspect"
    PREPARE = "prepare"
    TRAIN = "train"
    EVALUATE = "evaluate"
    PREDICT = "predict"
    VALIDATE_SUBMISSION = "validate-submission"
    RUN = "run"
    SMOKE = "smoke"


class Metric(StrEnum):
    NDCG = "ndcg"
    NDCG_10 = "ndcg_at_10"
    NDCG_30 = "ndcg_at_30"

    @property
    def cutoff(self) -> int | None:
        return _CUTOFFS[self]

    @property
    def catboost(self) -> str:
        return "NDCG:type=Base" if self.cutoff is None else f"NDCG:top={self.cutoff};type=Base"


_CUTOFFS = {Metric.NDCG: None, Metric.NDCG_10: 10, Metric.NDCG_30: 30}


class FeatureGroup(StrEnum):
    BASE = "base"
    QUALITY = "quality"
    CATEGORY_HISTORY = "category_history"
    ITEM_HISTORY = "item_history"
    EVENTS = "events"
    VECTOR_HISTORY = "vector_history"
    RELATIVE = "relative"
    CONTEXT = "context"


class Column(StrEnum):
    FEED_ID = "feed_id"
    ITEM_ID = "item_id"
    CATEGORY_ID = "category_id"
    TIMESTAMP = "timestamp"
    USER_ID = "user_id"
    TARGET = "target"
    POS = "pos"
    SCORE = "score"
    USER_EMBEDDING = "user_embedding"
    ITEM_INDEX = "item_id__embedding_idx"
    HISTORY_ITEM = "history__item_id"
    HISTORY_CATEGORY = "history__category_id"
    HISTORY_TYPE = "history__event_type"
    HISTORY_SOURCE = "history__event_source"
    HISTORY_INDEX = "history__item_id__embedding_idx"
    HISTORY_LENGTH = "_history_length"


KEYS = (Column.FEED_ID, Column.ITEM_ID)
BIN_FEATURES = ("f1", "f2", "f3", "f4", "f5")
CANDIDATE_COLUMNS = (Column.ITEM_ID, Column.CATEGORY_ID, *BIN_FEATURES, Column.ITEM_INDEX)
HISTORY_COLUMNS = (
    Column.HISTORY_ITEM,
    Column.HISTORY_CATEGORY,
    Column.HISTORY_TYPE,
    Column.HISTORY_SOURCE,
    Column.HISTORY_INDEX,
)
SCALAR_COLUMNS = (Column.FEED_ID, Column.TIMESTAMP, Column.USER_ID)
BASE_COLUMNS = (*SCALAR_COLUMNS, *CANDIDATE_COLUMNS, Column.USER_EMBEDDING, *HISTORY_COLUMNS)
FLAT_METADATA = (*KEYS, Column.TIMESTAMP, Column.HISTORY_LENGTH)

FeedKey = Annotated[int, Field(ge=INT32_MIN, le=INT32_MAX)]
ItemKey = Annotated[int, Field(ge=0, le=INT32_MAX)]
UserKey = Annotated[int, Field(ge=-(2**63), le=2**63 - 1)]
Code = Annotated[int, Field(ge=0, le=2**63 - 1)]
EmbeddingIndex = Annotated[int, Field(ge=MISSING_INDEX, le=2**63 - 1)]
Timestamp = Annotated[int, Field(ge=-62135596800, le=253402300799)]
BinValue = Annotated[float, Field(allow_inf_nan=True)] | None
VectorComponent = Annotated[float, Field(ge=-FLOAT32_MAX, le=FLOAT32_MAX)]


class Feed(Contract):
    """One source snapshot, preserving candidate and history array order."""

    model_config = ConfigDict(strict=True)
    feed_id: FeedKey
    timestamp: Timestamp
    user_id: UserKey
    item_id: Annotated[tuple[ItemKey, ...], Field(min_length=1)]
    category_id: tuple[Code, ...]
    f1: tuple[BinValue, ...]
    f2: tuple[BinValue, ...]
    f3: tuple[BinValue, ...]
    f4: tuple[BinValue, ...]
    f5: tuple[BinValue, ...]
    item_id__embedding_idx: tuple[EmbeddingIndex, ...]
    user_embedding: Annotated[
        tuple[VectorComponent, ...], Field(min_length=EMBEDDING_DIM, max_length=EMBEDDING_DIM)
    ]
    history__item_id: Annotated[tuple[Code, ...], Field(max_length=MAX_HISTORY)]
    history__category_id: tuple[Code, ...]
    history__event_type: tuple[Code, ...]
    history__event_source: tuple[Code, ...]
    history__item_id__embedding_idx: tuple[EmbeddingIndex, ...]
    target: tuple[Literal[0, 1], ...] | None = None
    pos: tuple[Code, ...] | None = None

    @field_validator(*BIN_FEATURES)
    @classmethod
    def validate_bins(cls, values: tuple[BinValue, ...]) -> tuple[BinValue, ...]:
        if any(value is not None and abs(value) > FLOAT32_MAX for value in values):
            raise ValueError("values must fit in float32 or be null/NaN")
        return values

    @model_validator(mode="after")
    def align(self) -> Self:
        for name in (*CANDIDATE_COLUMNS, Column.TARGET, Column.POS):
            values = getattr(self, name)
            if values is not None and len(values) != len(self.item_id):
                raise ValueError(f"{name}: expected {len(self.item_id)} values, got {len(values)}")
        for name in HISTORY_COLUMNS:
            values = getattr(self, name)
            if len(values) != len(self.history__item_id):
                raise ValueError(f"{name}: expected {len(self.history__item_id)} values, got {len(values)}")
        if len(set(self.item_id)) != len(self.item_id):
            raise ValueError(f"{Column.ITEM_ID}: duplicate key within feed")
        return self


class DType(StrEnum):
    FLOAT32 = "float32"
    INT64 = "int64"
    STRING = "string"


class FeatureSpec(Contract):
    name: str
    dtype: DType = DType.FLOAT32
    categorical: bool = False
    group: FeatureGroup
    version: Literal[1] = FEATURE_CONTRACT_VERSION

    @model_validator(mode="after")
    def check_dtype(self) -> Self:
        if self.categorical != (self.dtype in (DType.INT64, DType.STRING)):
            raise ValueError(f"{self.name}: unsupported feature dtype/categorical combination")
        return self


class FeatureSchema(Contract):
    feature_contract_version: Literal[1] = FEATURE_CONTRACT_VERSION
    columns: Annotated[tuple[FeatureSpec, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def unique_names(self) -> Self:
        if len(set(self.names)) != len(self.columns):
            raise ValueError("duplicate feature names")
        return self

    @property
    def names(self) -> list[str]:
        return [column.name for column in self.columns]

    @property
    def categorical_indices(self) -> list[int]:
        return [index for index, column in enumerate(self.columns) if column.categorical]


class FeatureState(Contract):
    feature_contract_version: Literal[1] = FEATURE_CONTRACT_VERSION
    event_types: tuple[Code, ...] = ()
    event_sources: tuple[Code, ...] = ()

    @field_validator("event_types", "event_sources")
    @classmethod
    def ordered_positive_codes(cls, values: tuple[int, ...]) -> tuple[int, ...]:
        if values != tuple(sorted(set(values))) or (values and values[0] == 0):
            raise ValueError("vocabulary must contain sorted unique positive codes")
        return values


class FeatureBatch(Contract):
    """Features for one complete feed. Keys and labels travel separately from X."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    feed: Feed
    values: dict[str, FeatureValues]

    @model_validator(mode="after")
    def align(self) -> Self:
        for name, values in self.values.items():
            if values.shape != (len(self.feed.item_id),):
                raise ValueError(f"{name}: expected one value per candidate of feed_id={self.feed.feed_id}")
        return self


def group_ranges(feed_ids: np.ndarray[tuple[int], np.dtype[np.int32]]) -> Iterator[tuple[int, int]]:
    start = 0
    for end in np.flatnonzero(feed_ids[1:] != feed_ids[:-1]) + 1:
        yield start, int(end)
        start = int(end)
    if len(feed_ids):
        yield start, len(feed_ids)
