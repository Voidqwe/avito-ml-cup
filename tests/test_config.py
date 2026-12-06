from pathlib import Path

import pytest

from avito_ranker.config import ModelConfig, load_settings
from avito_ranker.domain import Device


def test_settings_precedence_and_relative_path_bases(tmp_path, monkeypatch):
    cwd = tmp_path / "working"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("AVITO_RANKER_RESOURCES__THREADS", "3")
    monkeypatch.setenv("AVITO_RANKER_RESOURCES__SHARD_ROWS", "12")
    monkeypatch.setenv("AVITO_RANKER_CACHE_DIR", "env-cache")
    config = tmp_path / "config.yaml"
    config.write_text("data_dir: inputs\nresources:\n  threads: 4\n")
    settings = load_settings(config, run_dir=Path("cli-run"))
    assert settings.data_dir == tmp_path / "inputs"
    assert settings.run_dir == cwd / "cli-run"
    assert settings.cache_dir == cwd / "env-cache"
    assert settings.resources.threads == 4
    assert settings.resources.shard_rows == 12
    assert load_settings(config, threads=2).resources.threads == 2


def test_cpu_rejects_gpu_options_and_device_indices_are_unique():
    with pytest.raises(ValueError, match="require GPU"):
        ModelConfig(devices=(0,))
    with pytest.raises(ValueError, match="unique GPU indices"):
        ModelConfig(device=Device.GPU, devices=(1, 1))
