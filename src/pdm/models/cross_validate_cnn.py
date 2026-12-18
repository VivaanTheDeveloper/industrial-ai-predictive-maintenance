"""Cross-validate the CNN: ``python -m pdm.models.cross_validate_cnn``.

Uses the same windows, splits and metrics as ``cross_validate``, so the scores can be compared. Run
that first: the comparison table reads its results. Only the training loads are used.
"""

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pdm.config import PROJECT_ROOT, load_config
from pdm.data.manifest import read_manifest
from pdm.evaluate import summarise
from pdm.features.build import load_windows, read_table, table_path
from pdm.models.cnn1d import CNNClassifier, History
from pdm.models.cross_validate import (
    CLASSES,
    as_fault_or_normal,
    recall_by_fault_size,
    training_loads,
)
from pdm.report import save_confusion, save_table, save_training_curves
from pdm.splits import Split, cv_splits, leave_one_fault_size_out

TITLE = "M3 1D CNN"
SEEDS = 3


def cnn_out_of_fold(
    table: pd.DataFrame,
    windows: np.ndarray,
    splits: Iterable[Split],
    params: dict[str, Any],
    seed: int,
    target: str = "label",
) -> tuple[pd.DataFrame, dict[str, CNNClassifier]]:
    """Predict each evaluation window with a CNN that never saw its recording.

    Args:
        table: Feature table; only its metadata columns are used.
        windows: Raw windows, one per row of ``table``.
        splits: Train and evaluation row positions.
        params: CNN settings from the config file.
        seed: Seed for the starting weights, the batch order and dropout.
        target: Label column.

    Returns:
        Predictions in the format ``summarise`` expects, and the fitted model of each split.
    """
    parts, models = [], {}
    for split in splits:
        train, evaluation = table.iloc[split.train], table.iloc[split.evaluation]
        model = CNNClassifier(params, seed).fit(
            windows[split.train], train[target].to_numpy(), train["load_hp"].to_numpy()
        )
        parts.append(
            pd.DataFrame(
                {
                    "split": split.name,
                    "recording_id": evaluation["recording_id"].to_numpy(),
                    "label": evaluation[target].to_numpy(),
                    "predicted": model.predict(windows[split.evaluation]),
                }
            )
        )
        models[split.name] = model
        print(f"seed {seed} {target} {split.name}: {model.epochs_} epochs", flush=True)
    return pd.concat(parts, ignore_index=True), models


def compare(by_seed: pd.DataFrame, cv_dir: Path) -> pd.DataFrame:
    """Put the CNN, averaged over seeds, next to the feature-table models."""
    tasks = {
        "new_load_4class": "new_load_macro_f1",
        "new_size_4class": "new_size_macro_f1",
        "new_load_10class": "new_load_10class_macro_f1",
    }
    columns = {}
    for task, name in tasks.items():
        scores = pd.read_csv(cv_dir / f"{task}.csv").set_index("model")["macro_f1_mean"]
        scores[TITLE] = by_seed.loc[by_seed["task"] == task, "macro_f1_mean"].mean()
        columns[name] = scores
    return pd.DataFrame(columns).reset_index(names="model")


def main() -> None:
    """Train every fold and write the CNN results."""
    config = load_config()
    results = PROJECT_ROOT / config.paths.results / "cv"
    params = config.models["cnn"]
    table = training_loads(read_table(table_path(config)), config)
    manifest = read_manifest(PROJECT_ROOT / config.paths.manifest)
    windows = load_windows(table, manifest, PROJECT_ROOT / config.paths.raw, config)

    loads = list(cv_splits(table, config.splits))
    sizes = [
        split
        for load in config.splits.train_loads_hp
        for split in leave_one_fault_size_out(table, config.splits, load)
    ]
    in_ten = (table["label10"] != "").to_numpy()
    ten, ten_windows = table[in_ten].reset_index(drop=True), windows[in_ten]
    ten_loads = list(cv_splits(ten, config.splits))

    rows, new_size_predictions = [], []
    histories: dict[str, History] = {}
    for seed in range(config.seed, config.seed + SEEDS):
        new_load, models = cnn_out_of_fold(table, windows, loads, params, seed)
        new_size, _ = cnn_out_of_fold(table, windows, sizes, params, seed)
        ten_class, _ = cnn_out_of_fold(ten, ten_windows, ten_loads, params, seed, "label10")
        for task, predictions in {
            "new_load_4class": new_load,
            "fault_vs_normal": as_fault_or_normal(new_load),
            "new_size_4class": new_size,
            "new_load_10class": ten_class,
        }.items():
            summary = summarise(predictions)
            shared = {k: v for k, v in summary.items() if not k.startswith("recall_")}
            rows.append({"task": task, "seed": seed} | shared)
        new_size_predictions.append(new_size)
        if seed == config.seed:
            histories = {name: model.history_ for name, model in models.items()}
            save_confusion(new_load, CLASSES, results / "confusion_cnn", TITLE)
            save_confusion(
                new_size, CLASSES, results / "confusion_cnn_new_size", f"{TITLE}, new size"
            )

    by_seed = pd.DataFrame(rows).sort_values(["task", "seed"])
    recall = recall_by_fault_size(pd.concat(new_size_predictions), table)
    save_training_curves(histories, results / "cnn_training_curves")
    for name, frame in {
        "cnn_by_seed": by_seed,
        "cnn_new_size_recall": pd.DataFrame([{"model": TITLE} | recall]),
        "comparison": compare(by_seed, results),
    }.items():
        print(f"\n== {name}")
        print(save_table(frame, results / name))


if __name__ == "__main__":
    main()
