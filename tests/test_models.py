import numpy as np
import pandas as pd
import pytest

from pdm.config import load_config
from pdm.models.baseline import ThresholdRule
from pdm.models.classical import BalancedXGBClassifier, build_model
from pdm.models.cross_validate import feature_groups, out_of_fold, training_loads
from pdm.splits import cv_splits

CLASSES = ["normal", "ball", "outer_race"]


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def table() -> pd.DataFrame:
    """Three well-separated classes, with one recording of each per load."""
    rng = np.random.default_rng(0)
    rows = []
    for load in range(4):
        for i, label in enumerate(CLASSES):
            for _ in range(20):
                rows.append(
                    {
                        "recording_id": 10 * load + i,
                        "label": label,
                        "load_hp": load,
                        "use_for_training": True,
                        "use_for_evaluation": True,
                        "rms": 0.05 + 0.1 * i + rng.normal(0, 0.005),
                        "kurtosis": 3 + i + rng.normal(0, 0.1),
                    }
                )
    return pd.DataFrame(rows)


def test_rule_places_limits_between_normal_and_fault(table):
    rule = ThresholdRule().fit(table, table["label"])
    is_normal = table["label"] == "normal"
    assert table.loc[is_normal, "rms"].max() < rule.rms_limit_ < table.loc[~is_normal, "rms"].min()
    assert ((rule.predict(table) == "normal") == is_normal).all()


def test_rule_alarms_on_either_level_or_spikiness(table):
    rule = ThresholdRule().fit(table, table["label"])
    windows = pd.DataFrame({"rms": [0.05, 0.5, 0.05], "kurtosis": [3.0, 3.0, 20.0]})
    assert rule.predict(windows).tolist() == ["normal", "fault", "fault"]


@pytest.mark.parametrize("model_id", ["logistic_regression", "random_forest", "xgboost"])
def test_models_learn_separable_classes_without_leaking(config, table, model_id):
    table = training_loads(table, config)
    predictions = out_of_fold(
        table,
        cv_splits(table, config.splits),
        lambda: build_model(model_id, config.models[model_id], config.seed),
        ["rms", "kurtosis"],
    )
    assert len(predictions) == len(table)
    assert (predictions["label"] == predictions["predicted"]).mean() > 0.95


def test_training_loads_drops_the_test_load(config, table):
    assert set(training_loads(table, config)["load_hp"]) == {0, 1, 2}


def test_xgboost_wrapper_returns_labels_and_probabilities(table):
    model = BalancedXGBClassifier({"n_estimators": 10}).fit(table[["rms"]], table["label"])
    assert model.classes_.tolist() == sorted(CLASSES)
    np.testing.assert_allclose(model.predict_proba(table[["rms"]]).sum(axis=1), 1, atol=1e-5)
    assert set(model.predict(table[["rms"]])) <= set(CLASSES)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match="unknown model"):
        build_model("svm", {}, 0)


def test_feature_groups_cover_every_feature_once():
    names = ["rms", "kurtosis", "spectral_entropy", "band_0_500", "shaft_1x", "bpfi_h1", "bsf2_h1"]
    groups = feature_groups(names)
    parts = groups["time only"] + groups["frequency only"] + groups["envelope only"]
    assert sorted(parts) == sorted(names)
    assert "bpfi_h1" not in groups["all except envelope"]
