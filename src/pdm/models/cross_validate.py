"""Cross-validate every feature-table model: ``python -m pdm.models.cross_validate``.

Only the training loads are used. The held-out load is dropped before anything else happens.
"""

from collections.abc import Callable, Iterable
from functools import partial

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from pdm.config import PROJECT_ROOT, Config, load_config
from pdm.evaluate import FAULT, NORMAL, summarise
from pdm.features.build import feature_names, read_table, table_path
from pdm.models.baseline import ThresholdRule
from pdm.models.classical import build_model
from pdm.report import save_confusion, save_table
from pdm.splits import Split, cv_splits, leave_one_fault_size_out

CLASSES = ["normal", "inner_race", "ball", "outer_race"]
MODEL_NAMES = {
    "rule": "B0 RMS + kurtosis rule",
    "dummy": "B1 Most frequent class",
    "logistic_regression": "B1 Logistic regression",
    "random_forest": "M1 Random forest",
    "xgboost": "M2 XGBoost",
}
ENVELOPE_PREFIXES = ("bpfi", "bpfo", "bsf")
ABLATION_SEEDS = 5


def out_of_fold(
    table: pd.DataFrame,
    splits: Iterable[Split],
    make_model: Callable[[], BaseEstimator],
    features: list[str],
    target: str = "label",
) -> pd.DataFrame:
    """Predict each evaluation window with a model that never saw its recording."""
    parts = []
    for split in splits:
        train, evaluation = table.iloc[split.train], table.iloc[split.evaluation]
        model = make_model().fit(train[features], train[target])
        parts.append(
            pd.DataFrame(
                {
                    "split": split.name,
                    "recording_id": evaluation["recording_id"].to_numpy(),
                    "label": evaluation[target].to_numpy(),
                    "predicted": model.predict(evaluation[features]),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def training_loads(table: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Drop the held-out load so nothing below can use it by mistake."""
    return table[table["load_hp"].isin(config.splits.train_loads_hp)].reset_index(drop=True)


def as_fault_or_normal(predictions: pd.DataFrame) -> pd.DataFrame:
    """Merge all fault types, to compare any model with the two-way rule."""
    merged = predictions.copy()
    for column in ("label", "predicted"):
        merged[column] = merged[column].where(merged[column] == NORMAL, FAULT)
    return merged


def feature_groups(names: list[str]) -> dict[str, list[str]]:
    """Feature sets for checking which kind of feature does the work."""
    envelope = [n for n in names if n.startswith(ENVELOPE_PREFIXES)]
    frequency = [n for n in names if n.startswith(("spectral", "band", "shaft"))]
    time = [n for n in names if n not in envelope and n not in frequency]
    return {
        "all": names,
        "time only": time,
        "frequency only": frequency,
        "envelope only": envelope,
        "all except envelope": time + frequency,
    }


def recall_by_fault_size(predictions: pd.DataFrame, table: pd.DataFrame) -> dict[str, float]:
    """Share of windows given the right fault type, for each fault type and size."""
    size = table.groupby("recording_id")["fault_size_in"].first()
    faults = predictions[predictions["label"] != NORMAL]
    correct = faults["label"] == faults["predicted"]
    recall = correct.groupby([faults["label"], faults["recording_id"].map(size)]).mean()
    return {f"{label} {inches:.3f} in": float(value) for (label, inches), value in recall.items()}


def compare_feature_groups(
    table: pd.DataFrame, loads: list[Split], sizes: list[Split], config: Config
) -> pd.DataFrame:
    """Score a random forest on each feature set, averaged over several seeds."""
    rows = []
    for group, columns in feature_groups(feature_names(table)).items():
        scores = []
        for seed in range(config.seed, config.seed + ABLATION_SEEDS):
            params = config.models["random_forest"]
            make_model = partial(build_model, "random_forest", params, seed)
            scores.append(
                [
                    summarise(out_of_fold(table, splits, make_model, columns))["macro_f1_mean"]
                    for splits in (loads, sizes)
                ]
            )
        new_load, new_size = np.mean(scores, axis=0)
        rows.append(
            {
                "features": group,
                "count": len(columns),
                "new_load_macro_f1": float(new_load),
                "new_size_macro_f1": float(new_size),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    """Run every comparison and write the results folder."""
    config = load_config()
    results = PROJECT_ROOT / config.paths.results / "cv"
    table = training_loads(read_table(table_path(config)), config)
    names = feature_names(table)

    def maker(model_id: str) -> Callable[[], BaseEstimator]:
        if model_id == "rule":
            return ThresholdRule
        return partial(build_model, model_id, config.models.get(model_id, {}), config.seed)

    loads = list(cv_splits(table, config.splits))
    sizes = [
        split
        for load in config.splits.train_loads_hp
        for split in leave_one_fault_size_out(table, config.splits, load)
    ]
    ten = table[table["label10"] != ""].reset_index(drop=True)
    ten_loads = list(cv_splits(ten, config.splits))

    four_rows, two_rows, size_rows, recall_rows, ten_rows = [], [], [], [], []
    for model_id, title in MODEL_NAMES.items():
        predictions = out_of_fold(table, loads, maker(model_id), names)
        two_rows.append({"model": title} | summarise(as_fault_or_normal(predictions)))
        if model_id == "rule":
            continue
        four_rows.append({"model": title} | summarise(predictions))
        new_size = out_of_fold(table, sizes, maker(model_id), names)
        size_rows.append({"model": title} | summarise(new_size))
        recall_rows.append({"model": title} | recall_by_fault_size(new_size, table))
        ten_predictions = out_of_fold(ten, ten_loads, maker(model_id), names, "label10")
        ten_rows.append({"model": title} | summarise(ten_predictions))
        if model_id != "dummy":
            save_confusion(predictions, CLASSES, results / f"confusion_{model_id}", title)
            save_confusion(
                new_size, CLASSES, results / f"confusion_{model_id}_new_size", f"{title}, new size"
            )

    for name, rows in {
        "new_load_4class": four_rows,
        "fault_vs_normal": two_rows,
        "new_size_4class": size_rows,
        "new_size_recall": recall_rows,
        "new_load_10class": ten_rows,
        "feature_groups": compare_feature_groups(table, loads, sizes, config),
    }.items():
        print(f"\n== {name}")
        print(save_table(pd.DataFrame(rows), results / name, decimals=8))


if __name__ == "__main__":
    main()
