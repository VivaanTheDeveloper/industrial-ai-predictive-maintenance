"""Choose the final model and freeze every setting: ``python -m pdm.models.freeze``.

Run after tuning. Uses loads 0, 1 and 2 HP only. The output, ``configs/final_models.json``, is
committed before the 3 HP test is run, so the choice cannot have been influenced by it.
"""

import json
from typing import Any

import numpy as np
import pandas as pd

from pdm.config import PROJECT_ROOT, Config, load_config
from pdm.evaluate import macro_f1, summarise
from pdm.models.cross_validate import MODEL_NAMES, recall_by_fault_size
from pdm.models.cross_validate_cnn import TITLE
from pdm.models.tune import (
    MAX_NEW_LOAD_LOSS,
    TUNED,
    development_splits,
    load_data,
    predict_folds,
    run_trials,
    select,
    unbiased_new_size,
)
from pdm.report import save_table
from pdm.splits import cv_splits

TITLES = MODEL_NAMES | {"cnn": TITLE}
FINAL_MODELS = PROJECT_ROOT / "configs" / "final_models.json"
SEEDS = 3
SHUFFLES = 20


def choose_final(finalists: pd.DataFrame) -> str:
    """Best new-size score among models whose new-load score is close to the best."""
    allowed = finalists["new_load_macro_f1"] >= (
        finalists["new_load_macro_f1"].max() - MAX_NEW_LOAD_LOSS
    )
    return str(finalists.loc[finalists.loc[allowed, "new_size_macro_f1"].idxmax(), "model_id"])


def score_finalist(model_id: str, setting: dict[str, Any], config: Config) -> tuple[dict, dict]:
    """Score a chosen setting over several seeds, with the full set of metrics."""
    table, windows = load_data(setting["window"], tuple(config.splits.train_loads_hp))
    splits = development_splits(table, config)
    in_ten = (table["label10"] != "").to_numpy()
    ten = (table[in_ten].reset_index(drop=True), windows[in_ten])
    ten_splits = list(cv_splits(ten[0], config.splits))

    rows, new_size = [], []
    for seed in range(config.seed, config.seed + SEEDS):
        predictions = predict_folds(model_id, setting, (table, windows), splits, seed)
        is_size = predictions["split"].str.startswith("size_")
        load_summary = summarise(predictions[~is_size])
        size_summary = summarise(predictions[is_size])
        ten_class = predict_folds(model_id, setting, ten, ten_splits, seed, "label10")
        new_size.append(predictions[is_size])
        rows.append(
            {
                "new_load_macro_f1": load_summary["macro_f1_mean"],
                "new_size_macro_f1": size_summary["macro_f1_mean"],
                "new_load_10class_macro_f1": summarise(ten_class)["macro_f1_mean"],
                "new_load_false_alarm_rate": load_summary["false_alarm_rate"],
                "new_load_missed_fault_rate": load_summary["missed_fault_rate"],
                "new_size_missed_fault_rate": size_summary["missed_fault_rate"],
                "new_size_recording_accuracy": size_summary["recording_accuracy"],
            }
        )
    scores = pd.DataFrame(rows)
    spread = scores["new_size_macro_f1"]
    summary = scores.mean().to_dict() | {
        "new_size_seed_min": spread.min(),
        "new_size_seed_max": spread.max(),
    }
    return summary, recall_by_fault_size(pd.concat(new_size), table)


def shuffled_label_scores(model_id: str, setting: dict[str, Any], config: Config) -> list[float]:
    """New-load macro-F1 after mixing up which recording has which label.

    Labels move between whole recordings inside each load, so class sizes stay realistic. Nothing
    real is left to learn, so a high score would mean the evaluation itself leaks.
    """
    table, windows = load_data(setting["window"], tuple(config.splits.train_loads_hp))
    recordings = table.drop_duplicates("recording_id").set_index("recording_id")
    rng = np.random.default_rng(config.seed)
    scores = []
    for _ in range(SHUFFLES):
        shuffled = recordings.groupby("load_hp")["label"].transform(
            lambda labels: rng.permutation(labels.to_numpy())
        )
        mixed = table.assign(label=table["recording_id"].map(shuffled))
        predictions = predict_folds(
            model_id, setting, (mixed, windows), list(cv_splits(mixed, config.splits)), config.seed
        )
        scores.append(float(np.mean([macro_f1(f) for _, f in predictions.groupby("split")])))
    return scores


def main() -> None:
    """Score the finalists, choose one and write the frozen settings."""
    config = load_config()
    results = PROJECT_ROOT / config.paths.results / "tuning"
    cache_dir = PROJECT_ROOT / config.paths.interim / "tuning"
    settings, rows, recalls = {}, [], []
    for model_id in TUNED:
        trials = run_trials(model_id, config, cache_dir)
        best = trials.loc[select(trials)]
        settings[model_id] = {
            "window": int(best["window"]),
            "features": best["features"],
            "params": json.loads(best["params"]),
        }
        summary, recall = score_finalist(model_id, settings[model_id], config)
        rows.append(
            {"model_id": model_id, "model": TITLES[model_id]}
            | summary
            | {
                "new_size_unbiased": unbiased_new_size(trials),
                "new_size_before_tuning": trials["new_size"].iloc[0],
            }
        )
        recalls.append({"model": TITLES[model_id]} | recall)

    finalists = pd.DataFrame(rows)
    final = choose_final(finalists)
    print(save_table(finalists.drop(columns="model_id"), results / "finalists"))
    print(save_table(pd.DataFrame(recalls), results / "finalists_new_size_recall"))

    shuffled = shuffled_label_scores(final, settings[final], config)
    check = {
        "model": final,
        "shuffles": SHUFFLES,
        "shuffled_macro_f1_mean": round(float(np.mean(shuffled)), 4),
        "shuffled_macro_f1_max": round(max(shuffled), 4),
        "real_macro_f1": round(
            float(finalists.set_index("model_id").loc[final, "new_load_macro_f1"]), 4
        ),
    }
    print(check)
    for path, content in {
        results / "label_shuffle.json": check,
        FINAL_MODELS: {"final_model": final, "models": settings},
    }.items():
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
