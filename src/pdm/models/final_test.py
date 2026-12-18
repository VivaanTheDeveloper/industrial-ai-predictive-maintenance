"""The one-time test on the held-out load: ``python -m pdm.models.final_test``.

Every setting comes from ``configs/final_models.json``, which is frozen before this runs. The
script refuses to run without ``--use-test-set``, and refuses to run twice. ``--rehearse`` runs the
same code with 2 HP playing the part of the test load, to find bugs without touching 3 HP.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from pdm.config import PROJECT_ROOT, Config, load_config
from pdm.evaluate import summarise
from pdm.models.baseline import RULE_FEATURES, ThresholdRule
from pdm.models.cross_validate import CLASSES, as_fault_or_normal, out_of_fold
from pdm.models.freeze import FINAL_MODELS, SEEDS, TITLES
from pdm.models.tune import TUNED, load_data, predict_folds
from pdm.report import save_confusion, save_table
from pdm.splits import cross_load_split, leave_one_fault_size_out, leave_one_load_out

BASELINE = {"window": 2048, "features": "base", "params": {}}


def rehearsal(config: Config) -> Config:
    """Configuration where 3 HP does not exist and 2 HP is the test load."""
    splits = config.splits.model_copy(update={"loads_hp": (0, 1, 2), "test_load_hp": 2})
    return config.model_copy(update={"splits": splits})


def evaluate_model(model_id: str, setting: dict[str, Any], config: Config) -> dict[str, list]:
    """Test predictions for one model: one list entry per seed for each test."""
    table, windows = load_data(setting["window"], tuple(config.splits.loads_hp))
    in_ten = (table["label10"] != "").to_numpy()
    ten = (table[in_ten].reset_index(drop=True), windows[in_ten])
    test_load = config.splits.test_load_hp
    main_split = [cross_load_split(table, config.splits)]
    sizes = list(leave_one_fault_size_out(table, config.splits, test_load))
    lolo = list(leave_one_load_out(table, config.splits))
    ten_split = [cross_load_split(ten[0], config.splits)]

    seeds = range(config.seed, config.seed + (SEEDS if model_id in TUNED else 1))
    found: dict[str, list] = {"new_load": [], "new_size": [], "lolo": [], "ten_class": []}
    for seed in seeds:
        data = (table, windows)
        found["new_load"].append(predict_folds(model_id, setting, data, main_split, seed))
        found["new_size"].append(predict_folds(model_id, setting, data, sizes, seed))
        found["lolo"].append(predict_folds(model_id, setting, data, lolo, seed))
        found["ten_class"].append(predict_folds(model_id, setting, ten, ten_split, seed, "label10"))
    return found


def summary_rows(title: str, found: dict[str, list]) -> dict[str, dict]:
    """Summaries for one model.

    The first seed is the headline, because that is the model that gets saved and served. The range
    over seeds shows how much luck is involved.
    """

    def summary(test: str) -> dict:
        per_seed = [summarise(predictions)["macro_f1_mean"] for predictions in found[test]]
        return (
            {"model": title}
            | summarise(found[test][0])
            | {"seed_min": min(per_seed), "seed_max": max(per_seed)}
        )

    rows = {test: summary(test) for test in found}
    # A single test load has no spread over folds.
    for test in ("new_load", "ten_class"):
        for column in ("macro_f1_std", "macro_f1_worst_fold"):
            rows[test].pop(column)
    return rows


def run(config: Config, frozen: dict[str, Any], output: Path) -> None:
    """Score every model and write all tables."""
    tables: dict[str, list] = {
        name: [] for name in ("new_load", "new_size", "lolo", "ten_class", "fault_vs_normal")
    }
    for model_id, setting in ({"dummy": BASELINE} | frozen["models"]).items():
        found = evaluate_model(model_id, setting, config)
        for name, row in summary_rows(TITLES[model_id], found).items():
            tables[name].append(row)
        two_way = summarise(as_fault_or_normal(found["new_load"][0]))
        tables["fault_vs_normal"].append({"model": TITLES[model_id]} | two_way)
        if model_id in TUNED:
            title = TITLES[model_id]
            save_confusion(found["new_load"][0], CLASSES, output / f"confusion_{model_id}", title)
            save_confusion(
                found["new_size"][0],
                CLASSES,
                output / f"confusion_{model_id}_new_size",
                f"{title}, new size",
            )
            found["new_load"][0].to_csv(
                output / f"predictions_{model_id}.csv", index=False, lineterminator="\n"
            )
        print(f"{model_id} done", flush=True)

    table = load_data(BASELINE["window"], tuple(config.splits.loads_hp))[0]
    rule = out_of_fold(
        table, [cross_load_split(table, config.splits)], ThresholdRule, list(RULE_FEATURES)
    )
    tables["fault_vs_normal"].append(
        {"model": TITLES["rule"]} | summarise(as_fault_or_normal(rule))
    )
    for name, rows in tables.items():
        print(f"\n== {name}")
        print(save_table(pd.DataFrame(rows), output / name))


def main() -> None:
    """Parse the arguments, apply the safeguards and run."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true")
    mode.add_argument("--use-test-set", action="store_true")
    arguments = parser.parse_args()

    config = load_config()
    frozen = json.loads(FINAL_MODELS.read_text(encoding="utf-8"))
    if arguments.rehearse:
        output = PROJECT_ROOT / config.paths.interim / "final_test_rehearsal"
        run(rehearsal(config), frozen, output)
        return
    output = PROJECT_ROOT / config.paths.results / "final"
    if output.exists():
        parser.error(f"{output} exists: the test set has already been used")
    run(config, frozen, output)


if __name__ == "__main__":
    main()
