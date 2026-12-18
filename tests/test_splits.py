import numpy as np
import pandas as pd
import pytest

from pdm.config import load_config
from pdm.splits import (
    LeakageError,
    Split,
    check_no_leakage,
    cross_load_split,
    cv_splits,
    leave_one_fault_size_out,
    leave_one_load_out,
    make_split,
)

CONFIG = load_config().splits
CONDITIONS = [("normal", 0.0)] + [
    (label, size)
    for label in ("inner_race", "ball", "outer_race")
    for size in (0.007, 0.014, 0.021)
]


@pytest.fixture
def table() -> pd.DataFrame:
    """Four windows per recording; every second one overlaps its neighbours."""
    rows = []
    for load in range(4):
        for i, (label, size) in enumerate(CONDITIONS):
            for window in range(4):
                rows.append(
                    {
                        "recording_id": 100 * load + i,
                        "label": label,
                        "fault_size_in": size,
                        "load_hp": load,
                        "use_for_training": True,
                        "use_for_evaluation": window % 2 == 0,
                    }
                )
    return pd.DataFrame(rows)


def all_splits(table: pd.DataFrame) -> list[Split]:
    return [
        cross_load_split(table, CONFIG),
        *cv_splits(table, CONFIG),
        *leave_one_load_out(table, CONFIG),
        *leave_one_fault_size_out(table, CONFIG, 3),
        *leave_one_fault_size_out(table, CONFIG, 1),
    ]


def test_no_split_shares_a_recording_or_overlaps_evaluation_windows(table):
    splits = all_splits(table)
    assert len(splits) == 14
    for split in splits:
        train, evaluation = table.iloc[split.train], table.iloc[split.evaluation]
        assert set(train["recording_id"]).isdisjoint(evaluation["recording_id"])
        assert evaluation["use_for_evaluation"].all()
        assert set(evaluation["label"]) == set(table["label"])
        assert set(train["label"]) == set(table["label"])


def test_random_window_split_is_caught(table):
    shuffled = np.random.default_rng(0).permutation(len(table))
    with pytest.raises(LeakageError, match="both sides"):
        check_no_leakage(table, Split("random", shuffled[:100], shuffled[100:]))


def test_overlapping_evaluation_windows_are_caught(table):
    evaluation = np.flatnonzero(table["load_hp"] == 3)
    with pytest.raises(LeakageError, match="overlapping"):
        check_no_leakage(table, Split("overlap", np.flatnonzero(table["load_hp"] == 0), evaluation))


def test_final_test_holds_out_the_whole_load(table):
    split = cross_load_split(table, CONFIG)
    assert set(table.iloc[split.evaluation]["load_hp"]) == {3}
    assert set(table.iloc[split.train]["load_hp"]) == {0, 1, 2}


def test_cross_validation_never_touches_the_test_load(table):
    folds = list(cv_splits(table, CONFIG))
    assert [set(table.iloc[f.evaluation]["load_hp"]) for f in folds] == [{0}, {1}, {2}]
    for fold in folds:
        assert 3 not in set(table.iloc[np.r_[fold.train, fold.evaluation]]["load_hp"])


def test_leave_one_load_out_covers_every_load(table):
    folds = list(leave_one_load_out(table, CONFIG))
    assert [set(table.iloc[f.evaluation]["load_hp"]) for f in folds] == [{0}, {1}, {2}, {3}]


def test_fault_size_split_evaluates_only_an_unseen_size_and_load(table):
    for eval_load in (3, 1):
        for split in leave_one_fault_size_out(table, CONFIG, eval_load):
            train, evaluation = table.iloc[split.train], table.iloc[split.evaluation]
            sizes = set(evaluation["fault_size_in"]) - {0.0}
            assert len(sizes) == 1
            assert sizes.isdisjoint(train["fault_size_in"])
            assert set(evaluation["load_hp"]) == {eval_load}
            assert eval_load not in set(train["load_hp"])
            if eval_load != 3:
                assert 3 not in set(train["load_hp"])


def test_empty_side_is_rejected(table):
    nothing = pd.Series(False, index=table.index)
    with pytest.raises(ValueError, match="empty"):
        make_split(table, "bad", nothing, ~nothing)
