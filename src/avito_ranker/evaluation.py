"""Independent, equal-weight-per-feed validation of persisted score precision."""

from datetime import UTC, datetime

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from avito_ranker.domain import KEYS, Column, Contract, Metric, RankerError, group_ranges
from avito_ranker.features import EMBEDDING_MISSING


def ndcg(labels: NDArray[np.int8], scores: NDArray[np.float32]) -> dict[Metric, float]:
    if (
        labels.ndim != 1
        or scores.shape != labels.shape
        or not len(labels)
        or not ((labels == 0) | (labels == 1)).all()
        or not np.isfinite(scores).all()
    ):
        raise RankerError("NDCG requires aligned nonempty binary labels and finite scores")
    positives = int(labels.sum())
    if positives == 0:
        return dict.fromkeys(Metric, 1.0)
    ranked = labels[np.lexsort((labels, -scores.astype(np.float64)))]
    discounts = 1.0 / np.log2(np.arange(len(labels), dtype=np.float64) + 2)
    result = {}
    for metric in Metric:
        discount = discounts[: metric.cutoff]
        dcg = np.dot(ranked[: metric.cutoff], discount)
        result[metric] = float(dcg / discount[:positives].sum())
    return result


class MetricSummary(Contract):
    metrics: dict[Metric, float]
    feeds: int
    candidates: int
    positives: int
    groups_without_positives: int


class EvaluationReport(Contract):
    primary_metric: Metric
    catboost_eval_metric: str
    best_iteration: int | None
    score_dtype: str = "float32"
    overall: MetricSummary
    slices: dict[str, dict[str, MetricSummary]]
    durations_seconds: dict[str, float]


class _Totals(BaseModel):
    sums: dict[Metric, float] = Field(default_factory=lambda: dict.fromkeys(Metric, 0.0))
    feeds: int = 0
    candidates: int = 0
    positives: int = 0
    groups_without_positives: int = 0

    def add(self, metrics: dict[Metric, float], candidates: int, positives: int) -> None:
        self.feeds += 1
        self.candidates += candidates
        self.positives += positives
        self.groups_without_positives += int(positives == 0)
        for metric, value in metrics.items():
            self.sums[metric] += value

    def finish(self) -> MetricSummary:
        if not self.feeds:
            raise RankerError("empty validation set")
        return MetricSummary(
            metrics={metric: total / self.feeds for metric, total in self.sums.items()},
            feeds=self.feeds,
            candidates=self.candidates,
            positives=self.positives,
            groups_without_positives=self.groups_without_positives,
        )


class Evaluator:
    def __init__(self) -> None:
        self.totals = _Totals()
        self.slices: dict[str, dict[str, _Totals]] = {}

    def add(self, truth: pa.Table, predictions: pa.Table) -> None:
        for name in (*KEYS, Column.TARGET):
            if name not in predictions.column_names or not truth[name].equals(predictions[name]):
                raise RankerError(f"validation scores are not aligned with {name}")
        scores = predictions[Column.SCORE]
        if scores.type != pa.float32() or scores.null_count:
            raise RankerError("validation scores must use non-null float32 values")
        scores_array = scores.to_numpy()
        labels = truth[Column.TARGET].to_numpy()
        timestamp = truth[Column.TIMESTAMP].to_numpy()
        history_length = truth[Column.HISTORY_LENGTH].to_numpy()
        missing_embeddings = truth[EMBEDDING_MISSING].to_numpy()
        for start, end in group_ranges(truth[Column.FEED_ID].to_numpy()):
            group_labels = labels[start:end]
            metrics = ndcg(group_labels, scores_array[start:end])
            positives = int(group_labels.sum())
            self.totals.add(metrics, end - start, positives)
            day = datetime.fromtimestamp(int(timestamp[start]), UTC).date().isoformat()
            history = int(history_length[start])
            history_bucket = (
                "0" if history == 0 else "1-10" if history <= 10 else "11-30" if history <= 30 else "31+"
            )
            missing = int(missing_embeddings[start:end].sum())
            embedding_bucket = "none" if missing == 0 else "all" if missing == end - start else "some"
            for family_name, bucket in (
                ("utc_day", day),
                ("history_length", history_bucket),
                ("missing_candidate_embeddings", embedding_bucket),
            ):
                family = self.slices.setdefault(family_name, {})
                if bucket not in family:
                    family[bucket] = _Totals()
                family[bucket].add(metrics, end - start, positives)

    def finish(
        self, primary: Metric, best_iteration: int | None, timings: dict[str, float]
    ) -> EvaluationReport:
        return EvaluationReport(
            primary_metric=primary,
            catboost_eval_metric=primary.catboost,
            best_iteration=best_iteration,
            overall=self.totals.finish(),
            slices={
                name: {key: value.finish() for key, value in sorted(buckets.items())}
                for name, buckets in self.slices.items()
            },
            durations_seconds=timings,
        )
