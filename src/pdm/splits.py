"""Train/evaluation splits, and the checks that keep them honest.

Windows from one recording are near copies of each other. If some land in training and others in
evaluation, a model can score well by recognising the recording. Every split here is by whole
recording, and ``make_split`` refuses to build one that is not.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pdm.config import SplitsConfig


class LeakageError(ValueError):
    """Raised when a recording appears in both training and evaluation."""


@dataclass(frozen=True)
class Split:
    """Row positions in the feature table for one train/evaluation pair."""

    name: str
    train: np.ndarray
    evaluation: np.ndarray


def check_no_leakage(table: pd.DataFrame, split: Split) -> None:
    """Raise if training and evaluation share a recording, or if evaluation windows overlap."""
    train, evaluation = table.iloc[split.train], table.iloc[split.evaluation]
    shared = set(train["recording_id"]) & set(evaluation["recording_id"])
    if shared:
        raise LeakageError(f"{split.name}: recordings in both sides: {sorted(shared)}")
    if not evaluation["use_for_evaluation"].all():
        raise LeakageError(f"{split.name}: evaluation includes overlapping windows")


def make_split(table: pd.DataFrame, name: str, train: pd.Series, evaluation: pd.Series) -> Split:
    """Build a checked split from two row masks.

    Overlapping windows are kept only on the training side.
    """
    split = Split(
        name,
        np.flatnonzero(train & table["use_for_training"]),
        np.flatnonzero(evaluation & table["use_for_evaluation"]),
    )
    if split.train.size == 0 or split.evaluation.size == 0:
        raise ValueError(f"{name}: empty training or evaluation side")
    check_no_leakage(table, split)
    return split


def cross_load_split(table: pd.DataFrame, config: SplitsConfig) -> Split:
    """The final test: train on the training loads, evaluate on the held-out load.

    Use once per finished model, in M7.
    """
    held_out = table["load_hp"] == config.test_load_hp
    in_training = table["load_hp"].isin(config.train_loads_hp)
    return make_split(table, f"test_{config.test_load_hp}hp", in_training, held_out)


def cv_splits(table: pd.DataFrame, config: SplitsConfig) -> Iterator[Split]:
    """Cross-validation inside the training loads, for tuning and model selection.

    Folds are whole loads. Each load has exactly one Normal recording, so this is the only grouping
    that puts Normal in every fold. It also copies the final test, where the load is unseen.
    """
    for load in config.train_loads_hp:
        others = [other for other in config.train_loads_hp if other != load]
        yield make_split(
            table, f"cv_{load}hp", table["load_hp"].isin(others), table["load_hp"] == load
        )


def leave_one_load_out(table: pd.DataFrame, config: SplitsConfig) -> Iterator[Split]:
    """Robustness check over all loads, including the test load. Use after the final test."""
    for load in config.loads_hp:
        held_out = table["load_hp"] == load
        yield make_split(table, f"lolo_{load}hp", ~held_out, held_out)


def leave_one_fault_size_out(
    table: pd.DataFrame, config: SplitsConfig, eval_load_hp: int
) -> Iterator[Split]:
    """Evaluate on a fault size, and a load, that were never in training.

    CWRU re-records the same damaged bearings at each load, so the other splits always show the
    model the same physical fault. Here the evaluated fault is new. Normal has no fault size, so it
    is split by load, which also keeps its recordings apart.

    Args:
        table: Feature table.
        config: Loads available.
        eval_load_hp: Load to evaluate on. If it is a training load, the test load is left out
            completely, so this can be used during development.

    Yields:
        One split per fault size.
    """
    available = set(config.train_loads_hp) | {eval_load_hp}
    train_load = table["load_hp"].isin(available - {eval_load_hp})
    eval_load = table["load_hp"] == eval_load_hp
    normal = table["label"] == "normal"
    for size in sorted(table.loc[~normal, "fault_size_in"].unique()):
        held_out = table["fault_size_in"] == size
        yield make_split(
            table,
            f"size_{size:.3f}_at_{eval_load_hp}hp",
            train_load & ~held_out,
            eval_load & (held_out | normal),
        )
