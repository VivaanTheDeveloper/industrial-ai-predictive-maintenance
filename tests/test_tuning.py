import sys

import numpy as np
import pandas as pd
import pytest

from pdm.config import load_config
from pdm.features.build import compute_features
from pdm.features.sets import LEVEL_FEATURES, add_relative_features, feature_set
from pdm.models import final_test
from pdm.models.freeze import choose_final
from pdm.models.tune import (
    TUNED,
    add_means,
    parameter_trials,
    select,
    settings_for,
    unbiased_new_size,
    with_window,
)


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def features(config) -> pd.DataFrame:
    windows = np.random.default_rng(0).normal(size=(4, 4096))
    return add_relative_features(compute_features(windows, 1750, config))


def test_relative_features_compare_defects():
    columns = [f"{d}_h{h}" for d in ("bpfi", "bpfo", "bsf2") for h in (1, 2, 3)]
    table = pd.DataFrame([[8.0] * 3 + [2.0] * 3 + [4.0] * 3], columns=columns)
    added = add_relative_features(table).iloc[0]
    assert added["rel_bpfi_bpfo"] == pytest.approx(np.log(4))
    assert added["rel_bpfo_ball"] == pytest.approx(-np.log(2))
    # A fault that doubles every peak leaves the comparison unchanged.
    doubled = add_relative_features(table * 2).iloc[0]
    assert doubled["rel_bpfi_ball_h1"] == pytest.approx(added["rel_bpfi_ball_h1"])


def test_level_free_features_ignore_loudness(config):
    windows = np.random.default_rng(0).normal(size=(4, 4096))
    quiet, loud = (
        add_relative_features(compute_features(gain * windows, 1750, config)) for gain in (1, 50)
    )
    columns = feature_set(quiet, "level_free")
    np.testing.assert_allclose(quiet[columns], loud[columns], rtol=1e-6, atol=1e-9)
    assert not set(LEVEL_FEATURES) & set(columns)


def test_feature_sets(features):
    assert len(feature_set(features, "base")) == 32
    assert len(feature_set(features, "relative")) == 38
    with pytest.raises(ValueError, match="unknown feature set"):
        feature_set(features, "everything")


def test_window_change_leaves_the_rest_alone(config):
    changed = with_window(config, 4096)
    assert changed.segmentation.window_samples == 4096
    assert config.segmentation.window_samples == 2048
    assert changed.splits == config.splits


@pytest.mark.parametrize("model_id", TUNED)
def test_trials_start_from_the_config_and_are_unique(config, model_id):
    trials = parameter_trials(model_id, config)
    if model_id != "cnn":
        assert trials[0] == config.models[model_id]
    assert len({str(sorted(t.items(), key=str)) for t in trials}) == len(trials)
    assert settings_for(model_id, config)[0]["window"] == 2048


def make_trials(new_load: list[float], sizes: dict[str, list[float]]) -> pd.DataFrame:
    return add_means(pd.DataFrame({"cv_0hp": new_load} | sizes))


def test_selection_rule():
    trials = make_trials(
        [0.99, 0.995, 0.90],  # the last is too weak on new loads, whatever it does on sizes
        {"size_0.007_at_0hp": [0.6, 0.5, 0.9]},
    )
    assert select(trials) == 0


def test_unbiased_score_is_not_fooled_by_luck():
    # Each setting is lucky on one size. The best mean is 0.6, but a choice made on the other two
    # sizes never picks the setting that is lucky on the scored one.
    trials = make_trials(
        [1.0] * 3,
        {
            "size_0.007_at_0hp": [0.9, 0.4, 0.4],
            "size_0.014_at_0hp": [0.4, 0.9, 0.4],
            "size_0.021_at_0hp": [0.4, 0.4, 0.9],
        },
    )
    assert trials["new_size"].max() == pytest.approx(1.7 / 3)
    assert unbiased_new_size(trials) == pytest.approx(0.4)


def test_final_choice_needs_a_good_new_load_score():
    finalists = pd.DataFrame(
        {
            "model_id": ["a", "b", "c"],
            "new_load_macro_f1": [0.999, 0.995, 0.95],
            "new_size_macro_f1": [0.6, 0.7, 0.9],
        }
    )
    assert choose_final(finalists) == "b"


def test_rehearsal_never_includes_the_test_load(config):
    assert config.splits.test_load_hp not in final_test.rehearsal(config).splits.loads_hp


@pytest.mark.parametrize("arguments", [[], ["--use-test-set"]])
def test_final_test_refuses_without_the_flag_or_twice(config, monkeypatch, tmp_path, arguments):
    (tmp_path / config.paths.results / "final").mkdir(parents=True)
    frozen = tmp_path / "final_models.json"
    frozen.write_text("{}")
    monkeypatch.setattr(final_test, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(final_test, "FINAL_MODELS", frozen)
    monkeypatch.setattr(final_test, "run", lambda *_: pytest.fail("the test set was used"))
    monkeypatch.setattr(sys, "argv", ["final_test", *arguments])
    with pytest.raises(SystemExit):
        final_test.main()
