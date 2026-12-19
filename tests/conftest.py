"""A small model trained on synthetic signals, so these tests run without the CWRU data."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from pdm.config import load_config
from pdm.dsp.conditioning import condition
from pdm.features.build import compute_features
from pdm.features.sets import add_relative_features, feature_set
from pdm.models.classical import build_model
from pdm.models.tune import with_window
from pdm.segment import extract_windows, window_starts

FS, RPM, SIZE = 12_000, 1750, 4096
RATIOS = {"inner_race": 5.4152, "outer_race": 3.5848, "ball": 4.7135, "normal": None}


def make_signal(label: str, seed: int = 0, seconds: float = 4.0, fs: int = FS) -> np.ndarray:
    """Noise, plus ringing at the defect frequency of the fault."""
    rng = np.random.default_rng(seed)
    n = round(seconds * fs)
    signal = rng.normal(0, 0.05, n)
    if RATIOS[label]:
        t = np.arange(round(0.005 * fs)) / fs
        impacts = np.zeros(n)
        impacts[(np.arange(0, seconds, 60 / RPM / RATIOS[label]) * fs).astype(int)] = 1
        signal += np.convolve(impacts, np.exp(-1200 * t) * np.sin(2 * np.pi * 3000 * t))[:n]
    return signal


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    config = with_window(load_config(), SIZE)
    parts = []
    for label in RATIOS:
        for seed in range(2):
            signal = condition(make_signal(label, seed), FS, config.signal)
            windows = extract_windows(signal, window_starts(signal.size, SIZE, 0.5), SIZE)
            parts.append(compute_features(windows, RPM, config).assign(label=label))
    table = add_relative_features(pd.concat(parts, ignore_index=True))
    features = feature_set(table, "level_free")
    model = build_model("logistic_regression", {"C": 0.3, "max_iter": 5000}, 0)
    model.fit(table[features], table["label"])

    folder = tmp_path_factory.mktemp("model")
    joblib.dump(model, folder / "model.joblib")
    metadata = {
        "model_id": "tiny",
        "git_commit": "0123456789",
        "setting": {"window": SIZE},
        "seed": 0,
        "features": features,
        "train_loads_hp": [0],
        "train_rpm": [RPM, RPM],
        "train_windows": len(table),
        "config": config.model_dump(mode="json", exclude={"models", "paths", "alerts"}),
        "test_metrics": {"new_load": {"macro_f1_mean": 0.5}},
    }
    (folder / "metadata.json").write_text(json.dumps(metadata))
    return folder
