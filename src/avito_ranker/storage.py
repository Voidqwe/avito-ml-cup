"""Local filesystem primitives for publishing and validating artifacts."""

import errno
import hashlib
import json
import os
import sqlite3
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from avito_ranker.domain import RankerError, Split

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

Model = TypeVar("Model", bound=BaseModel)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(model: BaseModel) -> str:
    serialized = json.dumps(model.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode()).hexdigest()


def read_json(path: Path, model: type[Model]) -> Model:
    if not path.is_file():
        raise RankerError(f"Missing artifact: {path}")
    try:
        return model.model_validate_json(path.read_bytes())
    except ValueError as error:
        raise RankerError(f"{path}: {error}") from error


@contextmanager
def atomic_file(path: Path, *, replace: bool = False) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not replace and path.exists():
        raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    ) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        if replace:
            temporary.replace(path)
        elif sys.platform == "win32":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, model: BaseModel, *, replace: bool = False) -> None:
    with atomic_file(path, replace=replace) as temporary:
        temporary.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")


@contextmanager
def exclusive_lock(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as file:
        try:
            if sys.platform == "win32":
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            raise RankerError(f"Another process is using {path}") from error
        try:
            yield
        finally:
            if sys.platform == "win32":
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def atomic_directory(path: Path) -> Iterator[Path]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".stage.") as scratch:
        staging = Path(scratch) / "content"
        staging.mkdir()
        yield staging
        staging.rename(path)


@contextmanager
def key_database(scratch: Path) -> Iterator[sqlite3.Connection]:
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix=".key-check.") as temporary:
        connection = sqlite3.connect(Path(temporary) / "keys.sqlite")
        try:
            connection.execute("PRAGMA cache_size=-16384")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA synchronous=OFF")
            yield connection
        finally:
            connection.close()


class FeedIndex:
    """Track unique feeds across source files or cache shards with bounded RAM."""

    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection
        connection.execute("CREATE TABLE feeds (id INTEGER PRIMARY KEY, split TEXT NOT NULL)")

    def add(self, ids: Sequence[int], split: Split, source: Path) -> None:
        statement = "INSERT INTO feeds VALUES (?, ?)"
        try:
            with self.connection:
                self.connection.executemany(statement, ((feed_id, split) for feed_id in ids))
        except sqlite3.IntegrityError:
            seen: set[int] = set()
            for feed_id in ids:
                previous = self.connection.execute(
                    "SELECT split FROM feeds WHERE id = ?", (feed_id,)
                ).fetchone()
                if previous is not None or feed_id in seen:
                    origin = previous[0] if previous is not None else split
                    raise RankerError(
                        f"{split} {source}, feed_id={feed_id}: duplicate feed_id "
                        f"(already present in {origin})"
                    ) from None
                seen.add(feed_id)
            raise
