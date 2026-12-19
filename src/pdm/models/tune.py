"""Tune every model on the training loads: ``python -m pdm.models.tune [model ...]``.

The selection rule was fixed before any tuning score was seen:

1. Score each setting on new loads and on new fault sizes, using loads 0, 1 and 2 HP only.
2. Drop settings whose new-load score is more than ``MAX_NEW_LOAD_LOSS`` below the model's best.
3. Of the rest, take the highest new-size score. On a tie, take the earliest: trials are ordered
   from the untuned starting point, so a tie keeps the simpler setup.

Finished trials are kept in ``data/interim/tuning``, so an interrupted run continues where it
stopped. Delete that folder after changing features, splits or models.
"""

import json
import sys
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler

from pdm.config import PROJECT_ROOT, Config, load_config
from pdm.data.manifest import read_manifest
from pdm.evaluate import macro_f1
from pdm.features.build import build_table, load_windows
from pdm.features.sets import FEATURE_SETS, add_relative_features, feature_set
from pdm.models.classical import build_model
from pdm.models.cross_validate import out_of_fold
from pdm.models.cross_validate_cnn import cnn_out_of_fold
from pdm.splits import Split, cv_splits, leave_one_fault_size_out

MAX_NEW_LOAD_LOSS = 0.01
WINDOWS = (2048, 4096)
TRIALS = 12
CNN_SEEDS = 2
TUNED = ("logistic_regression", "random_forest", "xgboost", "cnn")

SPACES: dict[str, dict[str, list]] = {
    "logistic_regression": {"C": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 3, 10, 30, 100, 300]},
    "random_forest": {
        "min_samples_leaf": [1, 2, 5, 10, 20],
        "max_features": ["sqrt", 0.3, 0.6],
        "max_depth": [None, 4, 8],
    },
    "xgboost": {
        "n_estimators": [100, 300, 600],
        "max_depth": [1, 2, 3, 4, 6],
        "learning_rate": [0.03, 0.1, 0.3],
        "subsample": [0.5, 0.8, 1.0],
        "colsample_bytree": [0.3, 0.5, 0.8],
        "min_child_weight": [1, 5, 20],
        "reg_lambda": [1, 10],
    },
}
CNN_CHANGES = [
    {"max_epochs": 60},
    {"max_epochs": 60, "dropout": 0.5, "weight_decay": 0.01},
]


def parameter_trials(model_id: str, config: Config) -> list[dict[str, Any]]:
    """Settings to try, starting with the untuned ones from the config file."""
    start = config.models[model_id]
    if model_id == "cnn":
        return [start | change for change in CNN_CHANGES]
    space = SPACES[model_id]
    size = int(np.prod([len(values) for values in space.values()]))
    sampled = ParameterSampler(space, min(TRIALS - 1, size), random_state=config.seed)
    return [start] + [start | params for params in sampled]


def with_window(config: Config, samples: int) -> Config:
    """The same configuration with a different window length."""
    segmentation = config.segmentation.model_copy(update={"window_samples": samples})
    return config.model_copy(update={"segmentation": segmentation})


@cache
def load_data(samples: int, loads: tuple[int, ...]) -> tuple[pd.DataFrame, np.ndarray]:
    """Features and raw windows for the given loads. Files from other loads are never opened."""
    config = with_window(load_config(), samples)
    manifest = read_manifest(PROJECT_ROOT / config.paths.manifest)
    manifest = manifest[manifest["load_hp"].isin(loads)]
    raw_dir = PROJECT_ROOT / config.paths.raw
    table = add_relative_features(build_table(manifest, raw_dir, config))
    return table, load_windows(table, manifest, raw_dir, config)


def development_splits(table: pd.DataFrame, config: Config) -> list[Split]:
    """New-load folds, then new-size folds."""
    sizes = [
        split
        for load in config.splits.train_loads_hp
        for split in leave_one_fault_size_out(table, config.splits, load)
    ]
    return [*cv_splits(table, config.splits), *sizes]


def predict_folds(
    model_id: str,
    setting: dict[str, Any],
    data: tuple[pd.DataFrame, np.ndarray],
    splits: list[Split],
    seed: int,
    target: str = "label",
) -> pd.DataFrame:
    """Out-of-fold predictions for one model setting."""
    table, windows = data
    if model_id == "cnn":
        return cnn_out_of_fold(table, windows, splits, setting["params"], seed, target)[0]
    columns = feature_set(table, setting["features"])
    return out_of_fold(
        table, splits, lambda: build_model(model_id, setting["params"], seed), columns, target
    )


def fold_scores(predictions: pd.DataFrame) -> dict[str, float]:
    """Macro-F1 of each fold."""
    return {str(name): macro_f1(fold) for name, fold in predictions.groupby("split")}


def settings_for(model_id: str, config: Config) -> list[dict[str, Any]]:
    """Every combination of window, feature set and parameters, simplest first."""
    sets = ("raw",) if model_id == "cnn" else FEATURE_SETS
    return [
        {"window": window, "features": features, "params": params}
        for window in WINDOWS
        for features in sets
        for params in parameter_trials(model_id, config)
    ]


def run_trials(model_id: str, config: Config, cache_dir: Path) -> pd.DataFrame:
    """Score every setting of one model, one row per setting, with a column per fold."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{model_id}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            done[record["key"]] = record["scores"]

    seeds = range(config.seed, config.seed + (CNN_SEEDS if model_id == "cnn" else 1))
    rows = []
    for setting in settings_for(model_id, config):
        per_seed = []
        for seed in seeds:
            key = json.dumps(setting | {"seed": seed}, sort_keys=True)
            if key not in done:
                data = load_data(setting["window"], tuple(config.splits.train_loads_hp))
                splits = development_splits(data[0], config)
                done[key] = fold_scores(predict_folds(model_id, setting, data, splits, seed))
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps({"key": key, "scores": done[key]}) + "\n")
            per_seed.append(done[key])
        scores = pd.DataFrame(per_seed).mean().to_dict()
        rows.append(setting | {"params": json.dumps(setting["params"])} | scores)
    return add_means(pd.DataFrame(rows))


def add_means(trials: pd.DataFrame) -> pd.DataFrame:
    """Add the mean score over new-load folds and over new-size folds."""
    return trials.assign(
        new_load=trials.filter(regex="^cv_").mean(axis=1),
        new_size=trials.filter(regex="^size_").mean(axis=1),
    )


def select(trials: pd.DataFrame, new_size: pd.Series | None = None) -> int:
    """Row of the setting chosen by the rule at the top of this file."""
    score = trials["new_size"] if new_size is None else new_size
    allowed = trials["new_load"] >= trials["new_load"].max() - MAX_NEW_LOAD_LOSS
    return int(score[allowed].idxmax())


def unbiased_new_size(trials: pd.DataFrame) -> float:
    """New-size score when the scored size has no say in the choice of setting.

    The best of many trials looks better than it is, because luck helps it win. Here the setting is
    chosen on two fault sizes and scored on the third, for each size in turn.
    """
    folds = trials.filter(regex="^size_")
    sizes = sorted({column.split("_")[1] for column in folds})
    scores = []
    for size in sizes:
        held_out = folds.filter(regex=f"^size_{size}_")
        best = select(trials, folds.drop(columns=held_out.columns).mean(axis=1))
        scores.append(held_out.loc[best].mean())
    return float(np.mean(scores))


def main() -> None:
    """Tune the named models, or all of them."""
    config = load_config()
    results = PROJECT_ROOT / config.paths.results / "tuning"
    results.mkdir(parents=True, exist_ok=True)
    for model_id in sys.argv[1:] or TUNED:
        trials = run_trials(model_id, config, PROJECT_ROOT / config.paths.interim / "tuning")
        trials.round(6).to_csv(results / f"trials_{model_id}.csv", index=False, lineterminator="\n")
        best = trials.loc[select(trials)]
        print(
            f"{model_id}: {len(trials)} settings; start {trials['new_size'].iloc[0]:.3f}, "
            f"chosen {best['new_size']:.3f} (unbiased {unbiased_new_size(trials):.3f}), "
            f"new load {best['new_load']:.3f}\n  window {best['window']}, {best['features']}, "
            f"{best['params']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
