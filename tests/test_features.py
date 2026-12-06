import numpy as np
import pytest

from avito_ranker.config import FeatureConfig
from avito_ranker.domain import BIN_FEATURES, EMBEDDING_DIM, FeatureGroup, FeatureState, Feed
from avito_ranker.features import (
    COSINE_AVAILABLE,
    EMBEDDING_MISSING,
    ITEM_FIRST,
    ITEM_ZERO,
    LAST_SOURCE,
    LAST_TYPE,
    WEIGHTED_COSINE,
    FeatureArtifacts,
    FeaturePipeline,
    Similarity,
    fit_state,
)


def axis(index: int, value: float = 1) -> np.ndarray:
    vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    vector[index] = value
    return vector


def feed(*, with_history: bool = True) -> Feed:
    return Feed(
        feed_id=10,
        timestamp=1_735_689_600,
        user_id=9,
        item_id=(11, 12, 0, 13, 14),
        category_id=(1, 1, 0, 2, 2),
        f1=(0.5, 0.5, None, 1.0, float("nan")),
        f2=(0.1, 0.2, 0.3, 0.4, 0.5),
        f3=(0.0, 0.0, 0.0, 0.0, 0.0),
        f4=(0.0, 0.0, 0.0, 0.0, 0.0),
        f5=(0.0, 0.0, 0.0, 0.0, 0.0),
        item_id__embedding_idx=(0, 1, -1, 3, 4),
        user_embedding=tuple(float(x) for x in axis(0)),
        history__item_id=(0, 0, 11, 11, 12) if with_history else (),
        history__category_id=(0, 0, 1, 1, 1) if with_history else (),
        history__event_type=(0, 2, 0, 2, 9) if with_history else (),
        history__event_source=(0, 1, 0, 1, 11) if with_history else (),
        history__item_id__embedding_idx=(-1, 2, 0, 4, 1) if with_history else (),
        target=(1, 0, 0, 0, 0),
        pos=(0, 1, 2, 3, 4),
    )


@pytest.fixture
def context():
    config = FeatureConfig(short_window=2, recent_window=3, half_life_events=1)
    pipeline = FeaturePipeline(
        FeatureArtifacts.create(config, FeatureState(event_types=(2,), event_sources=(1,))), 2
    )
    items = np.stack([axis(0), axis(1), axis(0, 0), axis(0, 0), axis(0, -1)])
    history = np.stack([axis(0, 0), axis(1, -1), axis(0), axis(0, -1), axis(1)])
    return pipeline, items, history


def test_history_windows_top_three_availability_and_weights(context):
    pipeline, items, history = context
    v = pipeline.transform(feed(), items, history).values
    assert v[Similarity.EVENTS.feature("3")][0] == 2
    assert v[Similarity.UNIQUE.feature("3")][0] == 1
    assert v[Similarity.MEAN.feature("3")][0] == pytest.approx(0.5)
    assert v[Similarity.TOP3.feature("3")][0] == pytest.approx(1)
    assert v[Similarity.TOP3.feature("all")][0] == pytest.approx(0.5)
    assert v[Similarity.UNIQUE.feature("all")][0] == 2
    assert v[WEIGHTED_COSINE][0] == pytest.approx(0.125 / np.hypot(0.125, -0.4375))
    assert v["history_category_count_2"][0] == 0
    assert v["history_category_share_3"][0] == pytest.approx(1 / 3)
    assert v["history_category_weighted_share_3"][0] == pytest.approx(0.25 / 1.75)
    assert v["history_category_unique_share"][0] == 1
    assert v["history_type_unseen_share_all"][0] == pytest.approx(1 / 5)
    assert v["history_source_unseen_count_all"][0] == 1
    assert list(v[LAST_TYPE]) == ["MISSING", "UNSEEN", "NO_MATCH", "NO_MATCH", "NO_MATCH"]
    assert list(v[LAST_SOURCE]) == list(v[LAST_TYPE])
    assert v[ITEM_FIRST][2] == -1
    assert v["candidate_category_known"][2] == v["feed_category_count"][2] == 0
    assert v["history_category_count_all"][2] == 0
    assert (
        v[Similarity.PAIR_AVAILABLE.feature("all")][2] == v[Similarity.PAIR_AVAILABLE.feature("all")][3] == 0
    )
    np.testing.assert_array_equal(v[EMBEDDING_MISSING], [0, 0, 1, 0, 0])
    np.testing.assert_array_equal(v[ITEM_ZERO], [0, 0, 0, 1, 0])


@pytest.mark.parametrize("empty", [False, True])
def test_no_history_vectors_has_finite_neutral_features(context, empty):
    pipeline, items, history = context
    f = feed(with_history=not empty)
    f = f.model_copy(update={"history__item_id__embedding_idx": (-1,) * len(f.history__item_id)})
    v = pipeline.transform(f, items, np.zeros_like(history[: len(f.history__item_id)])).values
    for window in ("all", "3"):
        for similarity in Similarity:
            assert not v[similarity.feature(window)].any()
    for name, column in v.items():
        if name not in BIN_FEATURES and column.dtype.kind == "f":
            assert np.isfinite(column).all()


def test_negative_cosine_zero_profile_and_relative_masks(context):
    pipeline, items, _ = context
    f = feed().model_copy(
        update={
            "history__item_id": (0,),
            "history__category_id": (0,),
            "history__event_type": (0,),
            "history__event_source": (0,),
            "history__item_id__embedding_idx": (4,),
        }
    )
    v = pipeline.transform(f, items, np.stack([axis(0, -1)])).values
    assert v[Similarity.MAX.feature("all")][0] == -1
    assert v[Similarity.PAIR_AVAILABLE.feature("all")][0] == 1
    assert v[Similarity.TOP3_AVAILABLE.feature("all")][0] == 0
    np.testing.assert_array_equal(v[COSINE_AVAILABLE], [1, 1, 0, 0, 1])
    np.testing.assert_array_equal(v["embedding_cosine_percentile"], [1, 0.5, 0, 0, 0])
    np.testing.assert_array_equal(v["history_cosine_max_all_percentile"], [0, 0.5, 0, 0, 1])
    np.testing.assert_array_equal(v["history_cosine_max_all_deviation"], [-1, 0, 0, 0, 1])
    np.testing.assert_array_equal(v["f1_percentile"], [0.25, 0.25, 0, 1, 0])
    np.testing.assert_array_equal(v["f1_missing"], [0, 0, 1, 0, 1])
    f = f.model_copy(update={name: value * 2 for name, value in f if name.startswith("history__")})
    v = pipeline.transform(f, items, np.stack([axis(0), axis(0, -1)])).values
    assert v[Similarity.PROFILE_AVAILABLE.feature("all")][0] == 0
    assert v[Similarity.PAIR_AVAILABLE.feature("all")][0] == 1


def test_candidate_permutation_labels_and_positions_do_not_change_features(context):
    pipeline, items, history = context
    f = feed()
    expected = pipeline.transform(f, items, history).values
    permutation = [3, 0, 4, 2, 1]
    columns = ("item_id", "category_id", "item_id__embedding_idx", *BIN_FEATURES)
    changed = f.model_copy(
        update={
            **{name: tuple(getattr(f, name)[index] for index in permutation) for name in columns},
            "pos": (7,) * 5,
            "target": (0, 1, 0, 1, 0),
        }
    )
    actual = pipeline.transform(changed, items[permutation], history).values
    for name, values in actual.items():
        np.testing.assert_array_equal(values, expected[name][permutation])
    empty_feed = feed(with_history=False).model_copy(update={"feed_id": f.feed_id + 1})
    assert pipeline.transform(empty_feed, items, history[:0]).values[ITEM_FIRST][0] == -1


def test_train_vocab_schema_and_state_are_frozen(context):
    pipeline, items, history = context
    train = feed().model_copy(
        update={"history__event_type": (0, 2, 0, 2, 2), "history__event_source": (0, 1, 0, 1, 1)}
    )
    artifacts = pipeline.artifacts
    fitted = fit_state(artifacts.config, [train])
    assert fitted == artifacts.state
    restored = FeatureArtifacts.model_validate_json(artifacts.model_dump_json())
    actual = FeaturePipeline(restored, 2).transform(feed(), items, history).values
    assert restored.feature_schema.names == artifacts.feature_schema.names
    assert "history_type_9_count_all" not in actual
    assert "history_type_unseen_count_all" in actual
    for name, vector in pipeline.transform(feed(), items, history).values.items():
        np.testing.assert_array_equal(actual[name], vector)


def test_baseline_contract_and_explicit_relative_dependencies():
    baseline = FeatureArtifacts.create(FeatureConfig(groups=(FeatureGroup.BASE,)), FeatureState())
    assert set(baseline.feature_schema.names) == {
        *BIN_FEATURES,
        "category_id",
        "embedding_dot",
        "embedding_cosine",
        "embedding_missing",
    }
    assert len(baseline.feature_schema.categorical_indices) == 1
    with pytest.raises(ValueError, match="relative requires"):
        FeatureConfig(groups=(FeatureGroup.BASE, FeatureGroup.RELATIVE))
