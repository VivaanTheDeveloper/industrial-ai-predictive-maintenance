"""Models that work on the feature table."""

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


class BalancedXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBoost with text labels and balanced classes.

    XGBoost needs classes numbered from 0 and has no class-weight option for several classes, so
    each training window is weighted by how rare its class is.
    """

    def __init__(self, params: dict[str, Any] | None = None, random_state: int = 0) -> None:
        """Store settings; ``params`` are passed to ``XGBClassifier``."""
        self.params = params
        self.random_state = random_state

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> Self:
        """Fit on weighted windows."""
        self.classes_, encoded = np.unique(labels, return_inverse=True)
        self.model_ = XGBClassifier(**(self.params or {}), random_state=self.random_state)
        self.model_.fit(features, encoded, sample_weight=compute_sample_weight("balanced", encoded))
        return self

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Class probabilities, in the order of ``classes_``."""
        return self.model_.predict_proba(features)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Most likely class."""
        return self.classes_[self.predict_proba(features).argmax(axis=1)]


def build_model(model_id: str, params: dict[str, Any], seed: int) -> Pipeline:
    """Create an unfitted model.

    Scaling sits inside the pipeline, so in each fold it is learned from the training side only.
    Scaling the whole table first would leak information about the evaluation windows. Trees do not
    need scaling, because they only compare values with a limit.

    Args:
        model_id: One of ``dummy``, ``logistic_regression``, ``random_forest``, ``xgboost``.
        params: Settings from the config file.
        seed: Random seed.

    Raises:
        ValueError: If the model is unknown.
    """
    if model_id == "dummy":
        return make_pipeline(DummyClassifier(strategy="most_frequent"))
    if model_id == "logistic_regression":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(**params, class_weight="balanced", random_state=seed),
        )
    if model_id == "random_forest":
        return make_pipeline(
            RandomForestClassifier(**params, class_weight="balanced", random_state=seed, n_jobs=-1)
        )
    if model_id == "xgboost":
        return make_pipeline(BalancedXGBClassifier(params, random_state=seed))
    raise ValueError(f"unknown model {model_id!r}")
