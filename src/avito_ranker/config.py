"""Validated settings with YAML and explicit command-line overrides."""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import Field, NonNegativeInt, PositiveInt, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from avito_ranker.domain import (
    FEATURE_CONTRACT_VERSION,
    MAX_HISTORY,
    Contract,
    Device,
    FeatureGroup,
    Metric,
    RankerError,
    Split,
)


class FingerprintMode(StrEnum):
    CONTENT = "content"
    STAT = "stat"


class FeatureConfig(Contract):
    feature_contract_version: Literal[1] = FEATURE_CONTRACT_VERSION
    groups: tuple[FeatureGroup, ...] = tuple(FeatureGroup)
    short_window: Annotated[int, Field(ge=1, le=MAX_HISTORY)] = 10
    recent_window: Annotated[int, Field(ge=1, le=MAX_HISTORY)] = 30
    half_life_events: Annotated[float, Field(gt=0)] = 20.0

    @field_validator("groups")
    @classmethod
    def canonical_groups(cls, groups: tuple[FeatureGroup, ...]) -> tuple[FeatureGroup, ...]:
        if len(set(groups)) != len(groups):
            raise ValueError("duplicate feature groups")
        return tuple(group for group in FeatureGroup if group in groups)

    @model_validator(mode="after")
    def dependencies(self) -> Self:
        if FeatureGroup.BASE not in self.groups:
            raise ValueError("features.groups must include base")
        if FeatureGroup.RELATIVE in self.groups:
            missing = {FeatureGroup.QUALITY, FeatureGroup.VECTOR_HISTORY}.difference(self.groups)
            if missing:
                raise ValueError(f"relative requires {', '.join(sorted(missing))}")
        if self.short_window >= self.recent_window:
            raise ValueError("features.short_window must be less than recent_window")
        return self


class Resources(Contract):
    threads: PositiveInt = 8
    read_batch_feeds: PositiveInt = 64
    shard_feeds: PositiveInt = 1024
    shard_rows: PositiveInt = 65536
    similarity_rows: PositiveInt = 1024
    validation_batch_rows: PositiveInt = 32768
    inspect_sample_feeds: PositiveInt = 16


class Limits(Contract):
    train: PositiveInt | None = None
    val: PositiveInt | None = None
    test: PositiveInt | None = None

    def for_split(self, split: Split) -> int | None:
        return {Split.TRAIN: self.train, Split.VAL: self.val, Split.TEST: self.test}[split]


class SnapshotConfig(Contract):
    enabled: bool = False
    interval_seconds: PositiveInt = 600


class ModelConfig(Contract):
    device: Device = Device.CPU
    devices: tuple[NonNegativeInt, ...] | None = None
    gpu_ram_part: Annotated[float, Field(gt=0, le=1)] | None = None
    loss_function: Literal["YetiRank"] = "YetiRank"
    primary_metric: Metric = Metric.NDCG
    iterations: PositiveInt = 2000
    learning_rate: Annotated[float, Field(gt=0)] = 0.05
    depth: Annotated[int, Field(ge=1, le=16)] = 6
    l2_leaf_reg: Annotated[float, Field(ge=0)] = 5
    early_stopping_rounds: PositiveInt = 100
    use_best_model: bool = True
    log_period: PositiveInt = 100
    snapshots: SnapshotConfig = SnapshotConfig()

    @model_validator(mode="after")
    def compatible_device(self) -> Self:
        if self.device is Device.CPU and (self.devices is not None or self.gpu_ram_part is not None):
            raise ValueError("model.devices and model.gpu_ram_part require GPU")
        if self.devices is not None and (not self.devices or len(set(self.devices)) != len(self.devices)):
            raise ValueError("model.devices must contain unique GPU indices")
        return self


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AVITO_RANKER_", env_nested_delimiter="__", extra="forbid", frozen=True
    )
    data_dir: Path = Path("data/competition")
    cache_dir: Path = Path("cache")
    run_dir: Path = Path("runs/default")
    features: FeatureConfig = FeatureConfig()
    resources: Resources = Resources()
    model: ModelConfig = ModelConfig()
    limits: Limits = Limits()
    seed: Annotated[int, Field(ge=0, le=2**31 - 1)] = 666
    fingerprint_mode: FingerprintMode = FingerprintMode.CONTENT


def load_settings(
    config: Path | None = None,
    *,
    data_dir: Path | None = None,
    cache_dir: Path | None = None,
    run_dir: Path | None = None,
    threads: int | None = None,
) -> Settings:
    values = {}
    directories = {"data_dir": data_dir, "cache_dir": cache_dir, "run_dir": run_dir}
    if config is not None:
        config = config.resolve()
        document = yaml.safe_load(config.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise RankerError(f"{config}: expected a YAML mapping")
        values.update(document)
        for name in directories:
            if isinstance(values.get(name), str):
                values[name] = (config.parent / values[name]).resolve()
    for name, path in directories.items():
        if path is not None:
            values[name] = path.resolve()
    if threads is not None:
        resources = values.get("resources", {})
        if not isinstance(resources, dict):
            raise RankerError("resources: expected a YAML mapping")
        values["resources"] = {**resources, "threads": threads}
    settings = Settings(**values)
    return settings.model_copy(update={name: getattr(settings, name).resolve() for name in directories})
