import subprocess
import sys

import pytest

from avito_ranker.storage import atomic_file, exclusive_lock


def test_exclusive_lock_blocks_another_process_and_releases(tmp_path):
    lock_path = tmp_path / "общий каталог" / "run.lock"
    script = """
import sys
from pathlib import Path

from avito_ranker.domain import RankerError
from avito_ranker.storage import exclusive_lock

try:
    with exclusive_lock(Path(sys.argv[1])):
        pass
except RankerError:
    sys.exit(7)
"""
    command = [sys.executable, "-c", script, str(lock_path)]
    with exclusive_lock(lock_path):
        blocked = subprocess.run(command, capture_output=True, timeout=15, check=False)
        assert blocked.returncode == 7, blocked.stderr
    subprocess.run(command, capture_output=True, timeout=15, check=True)


def test_atomic_publish_preserves_an_output_created_before_commit(tmp_path):
    destination = tmp_path / "submission.parquet"
    with pytest.raises(FileExistsError), atomic_file(destination) as temporary:
        temporary.write_bytes(b"candidate")
        destination.write_bytes(b"existing")
    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]
