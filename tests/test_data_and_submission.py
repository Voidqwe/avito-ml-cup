from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from avito_ranker.application import prepare
from avito_ranker.config import Limits, Settings
from avito_ranker.data import IMPRESSIONS, Source, require_inputs
from avito_ranker.domain import Column, RankerError, Split
from avito_ranker.smoke import generate_competition
from avito_ranker.submission import SUBMISSION_SCHEMA, score_table, validate_submission


@pytest.fixture
def competition(tmp_path):
    root = tmp_path / "competition"
    generate_competition(root)
    return root


def test_memmap_split_local_missing_zero_and_bounds(competition):
    train = Source(competition, Split.TRAIN)
    test = Source(competition, Split.TEST)
    _, train_feed = next(train.feeds(2))
    _, test_feed = next(test.feeds(2))
    assert train_feed.item_id[0] == test_feed.item_id[0]
    assert train_feed.item_id__embedding_idx[0] == 0
    assert test_feed.item_id__embedding_idx[0] != 0
    vectors = train.store.take((0, -1))
    assert vectors.dtype == np.float32
    assert np.dot(vectors[0], vectors[0]) == 127**2
    assert not vectors[1].any()
    np.testing.assert_array_equal(vectors[0], test.store.take(test_feed.item_id__embedding_idx)[0])
    for invalid in (-2, train.store.rows):
        with pytest.raises(RankerError, match="index"):
            train.store.take((invalid,))


def _change_column(path: Path, column: str, index: int, row: object) -> None:
    table = pq.read_table(path)
    values = table[column].to_pylist()
    values[index] = row
    table = table.set_column(
        table.schema.get_field_index(column), column, pa.array(values, type=table[column].type)
    )
    pq.write_table(table, path)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        (Column.CATEGORY_ID, [1]),
        (Column.ITEM_ID, [11, 11, 13, 0, 15, 16]),
        (Column.TARGET, [2, 0, 0, 0, 0, 0]),
        ("f1", [float("inf")] * 6),
    ],
)
def test_malformed_arrays_include_feed_and_field(competition, column, value):
    path = competition / Split.TRAIN / IMPRESSIONS / "part-000.parquet"
    _change_column(path, column, 0, value)
    with pytest.raises(RankerError, match=rf"train .*part-000.*feed_id=1000[\s\S]*{column}"):
        next(Source(competition, Split.TRAIN).feeds(2))


@pytest.mark.parametrize("across_splits", [False, True])
def test_duplicate_feed_ids_even_outside_debug_limit(competition, tmp_path, across_splits):
    split = Split.VAL if across_splits else Split.TRAIN
    path = competition / split / IMPRESSIONS / "part-001.parquet"
    _change_column(path, Column.FEED_ID, 0, 1000)
    settings = Settings(data_dir=competition, cache_dir=tmp_path / "cache", limits=Limits(train=1, val=1))
    with pytest.raises(RankerError, match="feed_id=1000: duplicate feed_id"):
        prepare(settings, (Split.TRAIN, split) if across_splits else (Split.TRAIN,), lambda _: None)


def test_inputs_report_missing_paths(competition):
    missing = competition / "missing"
    with pytest.raises(RankerError, match="Missing competition inputs") as error:
        require_inputs(missing, tuple(Split), sample=True)
    assert str(missing / "train" / "impressions" / "part-*.parquet") in str(error.value)
    assert str(missing / "test" / "item_embeddings" / "data.meta") in str(error.value)


def _submission(path, feeds, items, scores, schema=SUBMISSION_SCHEMA):
    table = pa.Table.from_arrays(
        [pa.array(v, type=f.type) for v, f in zip((feeds, items, scores), schema, strict=True)], schema=schema
    )
    pq.write_table(table, path)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("duplicate", "duplicate"),
        ("missing", "missing="),
        ("extra", "extra="),
        ("dtype", "expected columns"),
        ("nan", "NaN"),
        ("inf", "infinity"),
        ("null", "null"),
        ("sample_duplicate", "duplicate"),
        ("sample_key_overflow", "outside the int32 range"),
    ],
)
def test_submission_exact_keys_types_and_scores(tmp_path, problem, message):
    sample, output = tmp_path / "sample.parquet", tmp_path / "output.parquet"
    _submission(sample, [1, 1, 0], [2, 3, 4], [0, 0, 0])
    feeds, items, scores = [0, 1, 1], [4, 3, 2], [0.8, -0.2, 0.4]
    schema = SUBMISSION_SCHEMA
    if problem == "duplicate":
        items[1] = items[2]
    elif problem == "missing":
        feeds.pop()
        items.pop()
        scores.pop()
    elif problem == "extra":
        items[1] = 8
    elif problem == "dtype":
        schema = schema.set(2, pa.field(Column.SCORE, pa.float64(), nullable=False))
    elif problem == "sample_duplicate":
        _submission(sample, [0, 0, 1], [4, 4, 2], [0, 0, 0])
    elif problem == "sample_key_overflow":
        _submission(
            sample,
            [0, 1, 2**31],
            [4, 3, 2],
            [0, 0, 0],
            SUBMISSION_SCHEMA.set(0, pa.field(Column.FEED_ID, pa.int64())),
        )
    else:
        scores[0] = {"nan": np.nan, "inf": np.inf, "null": None}[problem]
        schema = schema.set(2, pa.field(Column.SCORE, pa.float32(), nullable=True))
    _submission(output, feeds, items, scores, schema)
    with pytest.raises(RankerError, match=message):
        validate_submission(output, sample, tmp_path, batch_rows=1)


def test_submission_accepts_permuted_pairs_rejects_float32_overflow(tmp_path):
    sample, output = tmp_path / "sample.parquet", tmp_path / "output.parquet"
    _submission(sample, [1, 1, 0], [2, 3, 4], [0, 0, 0])
    _submission(output, [1, 0, 1], [3, 4, 2], [1, -1, 0.25])
    assert validate_submission(output, sample, tmp_path, batch_rows=1).rows == 3
    with pytest.raises(RankerError, match="conversion to float32"):
        score_table(pq.read_table(sample), [0, 1e50, 0])
