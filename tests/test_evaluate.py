import pandas as pd
import pytest

from pdm.evaluate import alarm_rates, confusion, macro_f1, majority_vote, summarise
from pdm.report import save_confusion, save_table


@pytest.fixture
def predictions() -> pd.DataFrame:
    rows = [
        # split, recording, actual, predicted
        ("a", 1, "normal", "normal"),
        ("a", 1, "normal", "normal"),
        ("a", 1, "normal", "ball"),
        ("a", 2, "ball", "ball"),
        ("a", 2, "ball", "inner_race"),
        ("a", 2, "ball", "ball"),
        ("b", 3, "normal", "normal"),
        ("b", 4, "ball", "normal"),
    ]
    return pd.DataFrame(rows, columns=["split", "recording_id", "label", "predicted"])


def test_alarm_rates_count_the_right_mistakes(predictions):
    # One of four Normal windows alarmed. One of four ball windows was called normal; the one
    # called inner race still raised an alarm, so it is not a missed fault.
    assert alarm_rates(predictions) == {"false_alarm_rate": 0.25, "missed_fault_rate": 0.25}


def test_macro_f1_weights_classes_equally():
    always_fault = pd.DataFrame({"label": ["normal"] + ["ball"] * 99, "predicted": ["ball"] * 100})
    assert macro_f1(always_fault) == pytest.approx(0.4975, abs=1e-3)


def test_majority_vote_gives_one_answer_per_recording(predictions):
    votes = majority_vote(predictions).set_index("recording_id")["predicted"]
    assert votes.to_dict() == {1: "normal", 2: "ball", 3: "normal", 4: "normal"}


def test_summary_averages_folds_and_pools_rates(predictions):
    summary = summarise(predictions)
    folds = [macro_f1(fold) for _, fold in predictions.groupby("split")]
    assert summary["macro_f1_mean"] == pytest.approx(sum(folds) / 2)
    assert summary["macro_f1_worst_fold"] == min(folds)
    assert summary["recall_ball"] == 0.5
    assert summary["recording_accuracy"] == 0.75


def test_confusion_has_actual_classes_in_rows(predictions):
    counts = confusion(predictions, ["normal", "ball", "inner_race"])
    assert counts.loc["ball", "inner_race"] == 1
    assert counts.loc["inner_race"].sum() == 0


def test_reports_are_written(predictions, tmp_path):
    markdown = save_table(pd.DataFrame({"model": ["x"], "score": [0.12345]}), tmp_path / "t")
    assert "| x | 0.123 |" in markdown
    save_confusion(predictions, ["normal", "ball", "inner_race"], tmp_path / "c", "Title")
    assert {p.name for p in tmp_path.iterdir()} == {"t.csv", "t.md", "c.csv", "c.png"}
