import json
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from avito_ranker.application import Inspection, evaluate, predict, prepare, run, train
from avito_ranker.bundle import METADATA_FILE, SCHEMA_FILE, load_bundle
from avito_ranker.cache import Cache
from avito_ranker.cli import app
from avito_ranker.config import FeatureConfig, FingerprintMode, Limits, ModelConfig, Settings, SnapshotConfig
from avito_ranker.data import IMPRESSIONS, sample_path
from avito_ranker.domain import (
    CANDIDATE_COLUMNS,
    Column,
    FeatureGroup,
    Metric,
    RankerError,
    Split,
    group_ranges,
)
from avito_ranker.model import SNAPSHOT_NAME, check_device, check_snapshot, fit_ranker
from avito_ranker.smoke import generate_competition, smoke
from avito_ranker.storage import sha256


def quiet(_: str) -> None:
    pass


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    path = tmp_path_factory.mktemp("ranking") / "проверка с пробелом"
    result = smoke(path, None, quiet)
    return path, result


def test_complete_run_and_relocated_process(completed):
    path, result = completed
    assert result.replay_matches
    assert result.run.submission_rows == 30
    assert result.run.validation.overall.feeds == 6
    assert set(result.run.validation.overall.metrics) == set(Metric)
    bundle = load_bundle(result.run.model_dir)
    assert bundle.ranker.tree_count_ > 1
    assert bundle.features.state.event_types == (1, 2)
    assert not (path / "relocated" / "competition" / Split.TRAIN).exists()
    assert (path / "run" / "validation_predictions.parquet").is_file()
    assert (path / "run" / "run.log").is_file()
    assert (path / "run" / "metrics.json").is_file()
    assert result.run.validation.durations_seconds["train"] > 0
    assert result.run.durations_seconds["validate-submission"] > 0


def test_caches_keep_groups_whole_and_exclude_nonfeatures(completed):
    _, result = completed
    train_cache = Cache(result.run.cache_manifests[Split.TRAIN])
    features = train_cache.manifest.features.feature_schema
    assert not {
        Column.FEED_ID,
        Column.ITEM_ID,
        Column.TIMESTAMP,
        Column.TARGET,
        Column.POS,
        Column.USER_ID,
        Column.ITEM_INDEX,
    }.intersection(features.names)
    seen = set()
    for _, table in train_cache.tables():
        ids = table[Column.FEED_ID].to_numpy()
        for start, stop in group_ranges(ids):
            assert stop - start == 6
            assert ids[start] not in seen
            assert table[Column.ITEM_ID][start].as_py() == 11
            assert len(table[Column.TARGET].slice(start, stop - start)) == 6
            seen.add(ids[start])
    assert len(seen) == train_cache.manifest.feeds


def test_predict_permutation_from_raw_test_only(completed, tmp_path):
    fixture, result = completed
    data = tmp_path / "test-only"
    shutil.copytree(fixture / "competition" / Split.TEST, data / Split.TEST)
    shutil.copy2(sample_path(fixture / "competition"), sample_path(data))
    for file in (data / Split.TEST / IMPRESSIONS).glob("*.parquet"):
        table = pq.read_table(file)
        for name in CANDIDATE_COLUMNS:
            column = table[name]
            table = table.set_column(
                table.schema.get_field_index(name),
                name,
                pa.array([v[::-1] for v in column.to_pylist()], type=column.type),
            )
        pq.write_table(table, file)
    settings = Settings(data_dir=data, cache_dir=tmp_path / "cache")
    output = tmp_path / "permuted.parquet"
    predict(settings, result.run.model_dir, output, quiet)
    left = pq.read_table(result.run.submission).sort_by(
        [(Column.FEED_ID, "ascending"), (Column.ITEM_ID, "ascending")]
    )
    right = pq.read_table(output).sort_by([(Column.FEED_ID, "ascending"), (Column.ITEM_ID, "ascending")])
    assert left.equals(right)


def test_cache_and_model_incompatibility(completed, tmp_path):
    _, result = completed
    train_manifest = result.run.cache_manifests[Split.TRAIN]
    train_cache = Cache(train_manifest)
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    with pytest.raises(RankerError, match="Incomplete"):
        Cache(incomplete)
    tampered = tmp_path / "tampered"
    shutil.copytree(train_manifest.parent, tampered)
    (tampered / train_cache.manifest.shards[0].name).write_bytes(b"truncated")
    with pytest.raises(RankerError, match="shard checksum"):
        Cache(tampered)
    wrong_features = FeatureConfig(groups=(FeatureGroup.BASE,))
    settings = Settings(features=wrong_features, data_dir=tmp_path / "missing", cache_dir=tmp_path)
    with pytest.raises(RankerError, match="feature settings"):
        predict(settings, result.run.model_dir, tmp_path / "submission.parquet", quiet)

    bundle = tmp_path / "bad-model"
    shutil.copytree(result.run.model_dir, bundle)
    schema = bundle / SCHEMA_FILE
    columns = json.loads(schema.read_text())
    columns["columns"].reverse()
    schema.write_text(json.dumps(columns))
    metadata = bundle / METADATA_FILE
    manifest = json.loads(metadata.read_text())
    manifest["checksums"][SCHEMA_FILE] = sha256(schema)
    metadata.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="saved feature schema differs"):
        load_bundle(bundle)


def test_fingerprints_prevent_stale_cache_reuse_and_stat_is_explicit(completed, tmp_path):
    fixture, _ = completed
    data = tmp_path / "copied"
    shutil.copytree(fixture / "competition" / Split.TRAIN, data / Split.TRAIN)
    settings = Settings(data_dir=data, cache_dir=tmp_path / "cache", limits=Limits(train=2))
    before = prepare(settings, [Split.TRAIN], quiet)[Split.TRAIN]
    assert before == prepare(settings, [Split.TRAIN], quiet)[Split.TRAIN]
    relocated = tmp_path / "relocated-data"
    shutil.copytree(data, relocated)
    portable = settings.model_copy(update={"data_dir": relocated})
    assert before == prepare(portable, [Split.TRAIN], quiet)[Split.TRAIN]
    file = data / Split.TRAIN / IMPRESSIONS / "part-000.parquet"
    original = pq.read_table(file)
    values = original["f1"].to_pylist()
    values[0][0] = 0.3
    pq.write_table(
        original.set_column(
            original.schema.get_field_index("f1"), "f1", pa.array(values, type=original["f1"].type)
        ),
        file,
    )
    after = prepare(settings, [Split.TRAIN], quiet)[Split.TRAIN]
    assert before != after
    weak = settings.model_copy(update={"fingerprint_mode": FingerprintMode.STAT})
    identity = Cache(prepare(weak, [Split.TRAIN], quiet)[Split.TRAIN]).manifest.identity
    assert identity.inputs.mode is FingerprintMode.STAT
    assert all(file.sha256 is None and file.mtime_ns is not None for file in identity.inputs.files)


def test_standalone_stages_and_resume_from_transferred_caches(completed, tmp_path):
    path, result = completed
    transferred = {}
    for split in Split:
        manifest = result.run.cache_manifests[split]
        target = tmp_path / split
        shutil.copytree(manifest.parent, target)
        transferred[split] = target / manifest.name

    progress_log = []
    settings = Settings(
        data_dir=tmp_path / "absent",
        cache_dir=tmp_path / "scratch",
        run_dir=tmp_path / "training",
        model=ModelConfig(
            iterations=4,
            depth=3,
            primary_metric=Metric.NDCG_30,
            early_stopping_rounds=3,
            snapshots=SnapshotConfig(enabled=True, interval_seconds=1),
            log_period=1,
        ),
    )
    # Produce a real CatBoost snapshot and leave the run before model publication.
    train_cache, val_cache = (Cache(transferred[split]) for split in (Split.TRAIN, Split.VAL))
    hardware = check_device(settings.model)
    check_snapshot(settings, train_cache, val_cache, hardware, resume=False)
    fit_ranker(settings, train_cache, val_cache, hardware, progress_log.append)
    assert (settings.run_dir / "catboost" / SNAPSHOT_NAME).is_file()
    with pytest.raises(RankerError, match="run directory is not empty"):
        train(settings, transferred[Split.TRAIN], transferred[Split.VAL], quiet)
    incompatible = settings.model_copy(update={"seed": settings.seed + 1})
    with pytest.raises(RankerError, match="snapshot parameters"):
        train(incompatible, transferred[Split.TRAIN], transferred[Split.VAL], quiet, resume=True)
    bundle = train(settings, transferred[Split.TRAIN], transferred[Split.VAL], quiet, resume=True)

    evaluation = evaluate(
        settings.model_copy(update={"run_dir": tmp_path / "evaluation"}),
        bundle.path,
        transferred[Split.VAL],
        quiet,
    )
    assert evaluation.overall.feeds == 6
    assert evaluation.primary_metric is Metric.NDCG_30
    assert bundle.ranker.get_all_params()["eval_metric"] == Metric.NDCG_30.catboost
    output = tmp_path / "cached_submission.parquet"
    predicted = predict(
        settings,
        bundle.path,
        output,
        quiet,
        test_manifest=transferred[Split.TEST],
        sample=sample_path(path / "competition"),
    )
    assert predicted.rows == 30
    assert np.isfinite(pq.read_table(output)[Column.SCORE].to_numpy()).all()


def test_dry_run_and_prepare_state_requirements(completed, tmp_path):
    fixture, result = completed
    settings = Settings(
        data_dir=fixture / "competition",
        cache_dir=tmp_path / "cache",
        run_dir=tmp_path / "would-be-run",
    )
    inspection = run(settings, quiet, dry_run=True)
    assert isinstance(inspection, Inspection)
    assert inspection.splits[Split.TEST].selected_feeds == 5
    assert not settings.run_dir.exists() and not settings.cache_dir.exists()
    with pytest.raises(RankerError, match="requires --state-manifest"):
        prepare(settings, [Split.VAL], quiet)
    debug = settings.model_copy(update={"limits": Limits(test=1)})
    built = prepare(debug, [Split.TEST], quiet, model_dir=result.run.model_dir)
    output = tmp_path / "debug.parquet"
    with pytest.raises(RankerError, match="debug test cache"):
        predict(settings, result.run.model_dir, output, quiet, test_manifest=built[Split.TEST])
    assert not output.exists()


def test_inspect_json_survives_ascii_pipes(completed):
    fixture, _ = completed
    data = fixture / "competition"
    result = CliRunner().invoke(app, ["inspect", "--data-dir", str(data)])
    assert result.exit_code == 0, result.output
    assert result.stdout.isascii()
    assert json.loads(result.stdout)["sample"] == str(sample_path(data))


def test_quick_scores_only_the_real_train_and_validation_prefixes(tmp_path, monkeypatch):
    data = tmp_path / "data" / "competition"
    generate_competition(data)
    for split, count, start in ((Split.TRAIN, 512, 1000), (Split.VAL, 128, 10_000)):
        impressions = data / split / IMPRESSIONS
        first = impressions / "part-000.parquet"
        table = pq.read_table(first)
        rows = table.take(np.arange(count) % table.num_rows)
        ids = pa.array(range(start, start + count), type=pa.int32())
        rows = rows.set_column(rows.schema.get_field_index(Column.FEED_ID), Column.FEED_ID, ids)
        pq.write_table(rows, first)
        (impressions / "part-001.parquet").write_bytes(b"Outside quick input prefix")
    shutil.rmtree(data / Split.TEST)
    sample_path(data).unlink()

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["quick"])
    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["train_feeds"] == 512
    assert report["validation"]["feeds"] == 128
    assert 0 <= report["validation"]["metrics"]["ndcg"] <= 1
    output = tmp_path / "runs" / "quick-cpu"
    bundle = load_bundle(output / "model")
    assert output.joinpath("metrics.json").is_file()
    assert pq.read_metadata(output / "validation_predictions.parquet").num_rows == 128 * 6
    for split, artifact in bundle.metadata.training_inputs.items():
        assert artifact.identity.selection.debug
        assert artifact.identity.inputs.mode is FingerprintMode.STAT
        assert [item.path for item in artifact.identity.inputs.files if item.input_schema] == [
            f"{split}/impressions/part-000.parquet"
        ]


def test_cli_commands_and_invalid_config(tmp_path):
    runner = CliRunner()
    help_result = runner.invoke(app, ["--help"])
    assert help_result.exit_code == 0
    assert "validate-submission" in help_result.stdout
    config = tmp_path / "config.yaml"
    config.write_text("wrong: true\n")
    result = runner.invoke(app, ["run", "--dry-run", "--config", str(config)])
    assert result.exit_code == 1
    assert "wrong" in result.output
