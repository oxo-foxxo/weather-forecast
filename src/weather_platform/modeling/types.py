from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np


class TargetGroup(StrEnum):
    TEMPERATURE = "temperature"
    WIND_GUST = "wind-gust"
    CONDITION = "condition"

    @property
    def registered_model_name(self) -> str:
        return f"moscow-weather-{self.value}"


class ModelFamily(StrEnum):
    PERSISTENCE = "persistence"
    SEASONAL_NAIVE = "seasonal_naive"
    WEEKDAY_NAIVE = "weekday_naive"
    ROLLING = "rolling"
    LINEAR = "linear"
    HIST_GRADIENT_BOOSTING = "hist_gradient_boosting"
    CATBOOST = "catboost"


@dataclass(frozen=True, slots=True)
class ModelPredictions:
    values: np.ndarray
    probabilities: np.ndarray | None = None
    classes: tuple[str, ...] = ()
