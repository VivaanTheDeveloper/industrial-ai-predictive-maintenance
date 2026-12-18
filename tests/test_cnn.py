import numpy as np
import pandas as pd
import pytest
import torch

from pdm.config import load_config
from pdm.models.cnn1d import CNNClassifier, History, WideKernelCNN, normalise
from pdm.models.cross_validate_cnn import TITLE, cnn_out_of_fold, compare
from pdm.report import save_training_curves
from pdm.splits import cv_splits

FS = 12000
PARAMS = {
    "max_epochs": 8,
    "patience": 8,
    "batch_size": 16,
    "learning_rate": 0.003,
    "weight_decay": 0.0,
    "dropout": 0.0,
}


@pytest.fixture
def data() -> tuple[pd.DataFrame, np.ndarray]:
    """Two classes that differ only in frequency, at random loudness, over three loads."""
    rng = np.random.default_rng(0)
    time = np.arange(1024) / FS
    rows, windows = [], []
    for load in range(3):
        for i, (label, frequency) in enumerate({"normal": 300, "ball": 3000}.items()):
            for _ in range(24):
                wave = np.sin(2 * np.pi * frequency * time + rng.uniform(0, 2 * np.pi))
                windows.append(rng.uniform(0.1, 10) * (wave + rng.normal(0, 0.2, time.size)))
                rows.append(
                    {
                        "recording_id": 10 * load + i,
                        "label": label,
                        "load_hp": load,
                        "use_for_training": True,
                        "use_for_evaluation": True,
                    }
                )
    return pd.DataFrame(rows), np.array(windows, dtype=np.float32)


def test_normalise_removes_loudness_and_offset():
    window = np.random.default_rng(0).normal(size=(2, 2048))
    np.testing.assert_allclose(normalise(5 * window + 3), normalise(window), atol=1e-5)


def test_network_is_small_and_returns_one_score_per_class():
    network = WideKernelCNN(4)
    assert network(torch.zeros(3, 2048)).shape == (3, 4)
    assert sum(p.numel() for p in network.parameters()) < 50_000


def test_cnn_learns_shape_on_unseen_loads(data):
    table, windows = data
    splits = cv_splits(table, load_config().splits)
    predictions, models = cnn_out_of_fold(table, windows, splits, PARAMS, seed=0)
    assert len(predictions) == len(table)
    assert (predictions["label"] == predictions["predicted"]).mean() > 0.95
    assert len(models) == 3


def test_same_seed_gives_same_model(data):
    table, windows = data
    labels, loads = table["label"].to_numpy(), table["load_hp"].to_numpy()
    first, second = (
        CNNClassifier(PARAMS | {"max_epochs": 2}, 1).fit(windows, labels, loads) for _ in range(2)
    )
    np.testing.assert_allclose(first.predict_proba(windows), second.predict_proba(windows))
    np.testing.assert_allclose(first.predict_proba(windows).sum(axis=1), 1, atol=1e-5)


def test_epoch_is_chosen_where_the_inner_loss_is_lowest(data):
    table, windows = data
    model = CNNClassifier(PARAMS | {"patience": 1}, 0).fit(
        windows, table["label"].to_numpy(), table["load_hp"].to_numpy()
    )
    assert model.epochs_ == np.argmin(model.history_.inner_loss) + 1


def test_one_load_is_not_enough(data):
    table, windows = data
    with pytest.raises(ValueError, match="two loads"):
        CNNClassifier(PARAMS, 0).fit(windows, table["label"].to_numpy(), np.zeros(len(table)))


def test_comparison_averages_seeds(tmp_path):
    tasks = ["new_load_4class", "new_size_4class", "new_load_10class"]
    for task in tasks:
        pd.DataFrame({"model": ["other"], "macro_f1_mean": [0.5]}).to_csv(tmp_path / f"{task}.csv")
    by_seed = pd.DataFrame({"task": tasks * 2, "macro_f1_mean": [0.6] * 3 + [0.8] * 3})
    table = compare(by_seed, tmp_path).set_index("model")
    assert table.loc[TITLE].tolist() == pytest.approx([0.7] * 3)
    assert table.loc["other"].tolist() == [0.5] * 3


def test_training_curves_are_saved(tmp_path):
    save_training_curves({"a": History([1, 0.5], [1, 0.6])}, tmp_path / "curves")
    assert {p.name for p in tmp_path.iterdir()} == {"curves.csv", "curves.png"}
