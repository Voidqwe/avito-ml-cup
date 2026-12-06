import numpy as np
import pyarrow as pa
import pytest
from catboost.utils import eval_metric

from avito_ranker.domain import Column, Metric, RankerError
from avito_ranker.evaluation import Evaluator, ndcg
from avito_ranker.submission import score_table


def test_pessimistic_ties_binary_gain_and_short_feeds():
    labels = np.asarray([1, 0, 0], dtype=np.int8)
    scores = np.asarray([1, 1, 0], dtype=np.float32)
    expected = 1 / np.log2(3)
    assert ndcg(labels, scores) == pytest.approx({metric: expected for metric in Metric})
    assert ndcg(labels[[1, 0, 2]], scores[[1, 0, 2]]) == ndcg(labels, scores)
    assert ndcg(labels * 0, scores) == {metric: 1 for metric in Metric}


def test_three_group_metrics_match_catboost():
    labels = np.asarray([1, 0, 0, *([0] * 35), 1, 1, 0, 0], dtype=np.int8)
    # This group's only positives land beyond both cutoffs.
    scores = np.asarray([3, 3, 0, *([1] * 35), 0, 0, -1, -2], dtype=np.float32)
    boundaries = (0, 3, 40, 42)
    groups = np.repeat([9, 1, 7], np.diff(boundaries))
    individual = [
        ndcg(labels[start:stop], scores[start:stop])
        for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    assert individual[1][Metric.NDCG] > individual[1][Metric.NDCG_10] == individual[1][Metric.NDCG_30] == 0
    for metric in Metric:
        actual = np.mean([values[metric] for values in individual])
        reference = eval_metric(labels.tolist(), scores.tolist(), metric.catboost, group_id=groups.tolist())[
            0
        ]
        assert actual == pytest.approx(reference, abs=1e-12)


def test_evaluator_uses_float32_precision_and_checks_alignment():
    truth = pa.table(
        {
            Column.FEED_ID: pa.array([7, 7], type=pa.int32()),
            Column.ITEM_ID: pa.array([1, 2], type=pa.int32()),
            Column.TARGET: pa.array([1, 0], type=pa.int8()),
            Column.TIMESTAMP: [0, 0],
            Column.HISTORY_LENGTH: [0, 0],
            "embedding_missing": [0, 1],
        }
    )
    predictions = score_table(truth, [1 + 1e-8, 1], labeled=True)
    assert predictions[Column.SCORE].to_pylist() == [1, 1]
    evaluator = Evaluator()
    evaluator.add(truth, predictions)
    report = evaluator.finish(Metric.NDCG_30, 3, {})
    assert report.overall.metrics[Metric.NDCG_30] == pytest.approx(1 / np.log2(3))
    assert report.catboost_eval_metric == Metric.NDCG_30.catboost
    assert report.slices["missing_candidate_embeddings"]["some"].feeds == 1
    with pytest.raises(RankerError, match="item_id"):
        evaluator.add(truth, predictions.take([1, 0]))
    wrong = predictions.set_column(3, Column.TARGET, pa.array([0, 1], type=pa.int8()))
    with pytest.raises(RankerError, match="target"):
        evaluator.add(truth, wrong)
