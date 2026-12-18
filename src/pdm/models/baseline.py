"""Baseline 0: the RMS and kurtosis rule from the original MATLAB project."""

from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from pdm.evaluate import FAULT, NORMAL

RULE_FEATURES = ("rms", "kurtosis")


class ThresholdRule(ClassifierMixin, BaseEstimator):
    """Call a window faulty if its RMS or its kurtosis is above a limit.

    The original limits came from simulated signals, so they mean nothing in g. Here both are chosen
    from training data, to give the best average of Normal and fault recall. The rule cannot say
    which part is damaged, so it is scored as fault vs normal only.
    """

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> Self:
        """Choose the two limits from training windows."""
        is_fault = np.asarray(labels) != NORMAL
        values = features[list(RULE_FEATURES)].to_numpy()
        candidates = [self._candidates(column, is_fault) for column in values.T]
        best = -1.0
        for rms_limit in candidates[0]:
            for kurtosis_limit in candidates[1]:
                alarm = (values[:, 0] > rms_limit) | (values[:, 1] > kurtosis_limit)
                score = (alarm[is_fault].mean() + (~alarm[~is_fault]).mean()) / 2
                if score > best:
                    best = score
                    self.rms_limit_, self.kurtosis_limit_ = float(rms_limit), float(kurtosis_limit)
        self.classes_ = np.array([FAULT, NORMAL])
        return self

    @staticmethod
    def _candidates(column: np.ndarray, is_fault: np.ndarray) -> np.ndarray:
        """Limits to try: the midpoint of any gap above Normal, then quantiles of Normal.

        ``fit`` keeps the first of equally good limits. The midpoint comes first because a limit
        sitting exactly on the loudest training window would raise false alarms on new data.
        """
        normal, fault = column[~is_fault], column[is_fault]
        above = fault[fault > normal.max()]
        midpoint = [(normal.max() + above.min()) / 2] if above.size else []
        return np.array([*midpoint, *np.quantile(normal, np.linspace(1, 0.5, 26))])

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Return ``fault`` or ``normal`` for each window."""
        alarm = (features["rms"] > self.rms_limit_) | (features["kurtosis"] > self.kurtosis_limit_)
        return np.where(alarm, FAULT, NORMAL)
