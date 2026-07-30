from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from enum import StrEnum

import numpy as np

from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.types import TargetGroup


class BaselineKind(StrEnum):
    PERSISTENCE = "persistence"
    SEASONAL_NAIVE = "seasonal_naive"
    WEEKDAY_NAIVE = "weekday_naive"
    ROLLING = "rolling"


class HistoricalBaseline:
    def __init__(
        self,
        *,
        kind: BaselineKind,
        target_group: TargetGroup,
        rolling_days: int = 7,
    ) -> None:
        self.kind = kind
        self.target_group = target_group
        self.rolling_days = rolling_days
        self._history: dict[date, np.ndarray | float | str] = {}

    def fit(self, dataset: SupervisedDataset) -> HistoricalBaseline:
        self._history = {
            observed_date: target
            for observed_date, target in zip(dataset.dates, dataset.targets, strict=True)
        }
        return self

    def predict(self, dates: tuple[date, ...]) -> np.ndarray:
        if not self._history:
            raise RuntimeError("Baseline is not fitted")
        predictions = [self._predict_one(valid_date) for valid_date in dates]
        if self.target_group is TargetGroup.CONDITION:
            result: np.ndarray = np.asarray(predictions, dtype=str)
            return result
        result = np.asarray(predictions, dtype=float)
        return result

    def predict_proba(
        self,
        dates: tuple[date, ...],
        *,
        labels: tuple[str, ...],
    ) -> np.ndarray:
        predicted = self.predict(dates)
        smoothing = 1e-6
        probabilities = np.full((len(dates), len(labels)), smoothing, dtype=float)
        label_index = {label: index for index, label in enumerate(labels)}
        for row_index, label in enumerate(predicted):
            probabilities[row_index, label_index[str(label)]] = 1.0
        normalized: np.ndarray = probabilities / probabilities.sum(axis=1, keepdims=True)
        return normalized

    def _predict_one(self, valid_date: date) -> np.ndarray | float | str:
        previous_dates = sorted(item for item in self._history if item < valid_date)
        if not previous_dates:
            raise ValueError(f"No baseline history before {valid_date}")
        offset = {
            BaselineKind.PERSISTENCE: 1,
            BaselineKind.WEEKDAY_NAIVE: 7,
            BaselineKind.SEASONAL_NAIVE: 365,
        }.get(self.kind)
        if offset is not None:
            exact = self._history.get(valid_date - timedelta(days=offset))
            if exact is not None:
                return exact
            return self._history[previous_dates[-1]]
        recent = [self._history[item] for item in previous_dates[-self.rolling_days :]]
        if self.target_group is TargetGroup.CONDITION:
            counts = Counter(str(item) for item in recent)
            return min(counts, key=lambda label: (-counts[label], label))
        median_value = np.median(np.asarray(recent, dtype=float), axis=0)
        if self.target_group is TargetGroup.TEMPERATURE:
            return np.asarray(median_value, dtype=float)
        return float(median_value)
