"""Exact disk-backed validation of flat submission keys and float32 scores."""

import sqlite3
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from avito_ranker.domain import KEYS, Column, Contract, RankerError
from avito_ranker.storage import key_database

SUBMISSION_SCHEMA = pa.schema(
    [pa.field(key, pa.int32(), nullable=False) for key in KEYS]
    + [pa.field(Column.SCORE, pa.float32(), nullable=False)]
)


class SubmissionReport(Contract):
    rows: int


def score_table(truth: pa.Table, scores: object, *, labeled: bool = False) -> pa.Table:
    raw = np.asarray(scores)
    if raw.shape != (truth.num_rows,) or raw.dtype.kind not in "fiu":
        raise RankerError("expected one real score per candidate")
    with np.errstate(over="ignore", invalid="ignore"):
        cast = raw.astype(np.float32)
    if not np.isfinite(cast).all():
        raise RankerError("scores must be finite after conversion to float32")
    arrays = [pc.cast(truth[key], pa.int32(), safe=True) for key in KEYS]
    if any(array.null_count for array in arrays):
        raise RankerError("score keys contain nulls")
    result = pa.Table.from_arrays([*arrays, pa.array(cast)], schema=SUBMISSION_SCHEMA)
    if labeled:
        result = result.append_column(
            pa.field(Column.TARGET, pa.int8(), nullable=False), truth[Column.TARGET]
        )
    return result


def check_header(path: Path, *, sample: bool = False) -> None:
    if not path.is_file():
        raise RankerError(f"Missing {'sample' if sample else 'submission'}: {path}")
    with pq.ParquetFile(path) as file:
        schema = file.schema_arrow
        if sample:
            allowed = {*KEYS, Column.SCORE}
            names = set(schema.names)
            if (
                len(names) != len(schema.names)
                or not set(KEYS).issubset(names)
                or not names <= allowed
                or any(not pa.types.is_integer(schema.field(key).type) for key in KEYS)
            ):
                raise RankerError(f"{path}: expected integer feed_id/item_id and optional score in sample")
        elif schema.names != SUBMISSION_SCHEMA.names or schema.types != SUBMISSION_SCHEMA.types:
            raise RankerError(f"{path}: expected columns feed_id:int32, item_id:int32, score:float32")
        if not file.metadata.num_rows:
            raise RankerError(f"{path}: expected a nonempty Parquet file")


def _decode_key(key: int) -> tuple[int, int]:
    item = key & 0xFFFFFFFF
    return key >> 32, item if item < 2**31 else item - 2**32


def _load_keys(connection: sqlite3.Connection, path: Path, sample: bool, batch_rows: int) -> int:
    check_header(path, sample=sample)
    table = "sample_keys" if sample else "prediction_keys"
    connection.execute(f"CREATE TABLE {table} (key INTEGER PRIMARY KEY)")
    rows = 0
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(batch_size=batch_rows, use_threads=False):
            arrays = [batch.column(batch.schema.get_field_index(key)) for key in KEYS]
            if any(array.null_count for array in arrays):
                raise RankerError(f"{path}: null in feed_id/item_id")
            try:
                feeds, items = [
                    pc.cast(array, pa.int32(), safe=True).to_numpy().astype(np.int64) for array in arrays
                ]
            except pa.ArrowInvalid as error:
                raise RankerError(f"{path}: key outside the int32 range") from error
            if not sample:
                scores = batch.column(batch.schema.get_field_index(Column.SCORE))
                if scores.null_count or not np.isfinite(scores.to_numpy()).all():
                    raise RankerError(f"{path}: score contains null, NaN or infinity")
            keys = ((feeds << 32) | (items & 0xFFFFFFFF)).tolist()
            try:
                with connection:
                    connection.executemany(f"INSERT INTO {table} VALUES (?)", ((key,) for key in keys))
            except sqlite3.IntegrityError:
                seen: set[int] = set()
                for key in keys:
                    exists = connection.execute(f"SELECT 1 FROM {table} WHERE key = ?", (key,)).fetchone()
                    if key in seen or exists:
                        raise RankerError(
                            f"{path}: duplicate (feed_id, item_id) {_decode_key(key)}"
                        ) from None
                    seen.add(key)
                raise
            rows += len(keys)
    return rows


def validate_submission(submission: Path, sample: Path, scratch: Path, batch_rows: int) -> SubmissionReport:
    with key_database(scratch) as connection:
        expected = _load_keys(connection, sample, sample=True, batch_rows=batch_rows)
        actual = _load_keys(connection, submission, sample=False, batch_rows=batch_rows)
        missing = connection.execute(
            "SELECT key FROM sample_keys LEFT JOIN prediction_keys USING (key) "
            "WHERE prediction_keys.key IS NULL LIMIT 1"
        ).fetchone()
        extra = connection.execute(
            "SELECT key FROM prediction_keys LEFT JOIN sample_keys USING (key) "
            "WHERE sample_keys.key IS NULL LIMIT 1"
        ).fetchone()
        if missing or extra or actual != expected:
            details = (
                f"key mismatch: {actual:,} predictions for {expected:,} sample rows, "
                f"missing={_decode_key(missing[0]) if missing else None}, "
                f"extra={_decode_key(extra[0]) if extra else None}"
            )
            raise RankerError(f"{submission}: {details}")
    return SubmissionReport(rows=actual)
