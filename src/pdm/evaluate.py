"""Metrics for fault diagnosis.

Accuracy alone would mislead here: fault windows outnumber Normal ones by about 15 to 1, so a model
that always says "outer race" looks decent. Macro-F1 gives every class equal weight, and the false
alarm and missed-fault rates show the two mistakes a maintenance team cares about.
"""

import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

NORMAL = "normal"
FAULT = "fault"


def macro_f1(predictions: pd.DataFrame) -> float:
    """Average of the per-class F1 scores, over the classes that are present."""
    labels = sorted(predictions["label"].unique())
    return float(
        f1_score(
            predictions["label"],
            predictions["predicted"],
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )


def alarm_rates(predictions: pd.DataFrame) -> dict[str, float]:
    """False alarms among Normal windows, and missed faults among fault windows.

    A fault given the wrong fault type still raises an alarm, so it is not a missed fault.
    """
    is_normal = predictions["label"] == NORMAL
    said_normal = predictions["predicted"] == NORMAL
    return {
        "false_alarm_rate": float((~said_normal[is_normal]).mean()),
        "missed_fault_rate": float(said_normal[~is_normal].mean()),
    }


def majority_vote(predictions: pd.DataFrame) -> pd.DataFrame:
    """One prediction per recording: the most common window prediction."""
    return (
        predictions.groupby(["split", "recording_id"])
        .agg(label=("label", "first"), predicted=("predicted", lambda p: p.mode().iloc[0]))
        .reset_index()
    )


def confusion(predictions: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Window counts, with the true class in rows and the predicted class in columns."""
    counts = confusion_matrix(predictions["label"], predictions["predicted"], labels=labels)
    return pd.DataFrame(counts, index=labels, columns=labels)


def summarise(predictions: pd.DataFrame) -> dict[str, float]:
    """Reduce cross-validation predictions to one row of metrics.

    Macro-F1 is averaged over folds, so its spread shows how much the result depends on the load.
    The rates are pooled over folds, because one fold has too few Normal windows to be useful.

    Args:
        predictions: Columns ``split``, ``recording_id``, ``label`` and ``predicted``.
    """
    folds = pd.Series({name: macro_f1(fold) for name, fold in predictions.groupby("split")})
    votes = majority_vote(predictions)
    correct = predictions["label"] == predictions["predicted"]
    recall = correct.groupby(predictions["label"]).mean()
    return {
        "macro_f1_mean": float(folds.mean()),
        "macro_f1_std": float(folds.std(ddof=0)),
        "macro_f1_worst_fold": float(folds.min()),
        **alarm_rates(predictions),
        **{f"recall_{label}": float(value) for label, value in recall.items()},
        "recording_accuracy": float((votes["label"] == votes["predicted"]).mean()),
        "recordings": len(votes),
        "windows": len(predictions),
    }
