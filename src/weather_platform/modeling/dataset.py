from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from weather_platform.features.contract import TrainingExample
from weather_platform.modeling.types import TargetGroup


@dataclass(frozen=True, slots=True)
class SupervisedDataset:
    dates: tuple[date, ...]
    features: pd.DataFrame
    targets: np.ndarray

    def select(self, *, start: date, end: date) -> SupervisedDataset:
        mask = np.asarray([start <= value <= end for value in self.dates])
        indices = np.flatnonzero(mask)
        if not indices.size:
            raise ValueError(f"No examples between {start} and {end}")
        return SupervisedDataset(
            dates=tuple(self.dates[index] for index in indices),
            features=self.features.iloc[indices].reset_index(drop=True),
            targets=self.targets[indices],
        )


def build_supervised_dataset(
    examples: tuple[TrainingExample, ...],
    *,
    target_group: TargetGroup,
) -> SupervisedDataset:
    if not examples:
        raise ValueError("Training examples cannot be empty")
    ordered = tuple(sorted(examples, key=lambda item: item.features.valid_date))
    dates = tuple(item.features.valid_date for item in ordered)
    if len(dates) != len(set(dates)):
        raise ValueError("Training example dates must be unique")
    features = pd.DataFrame([item.features.as_dict() for item in ordered])
    targets: np.ndarray
    if target_group is TargetGroup.TEMPERATURE:
        targets = np.asarray(
            [
                (
                    item.targets.temperature_min,
                    item.targets.temperature_mean,
                    item.targets.temperature_max,
                )
                for item in ordered
            ],
            dtype=float,
        )
    elif target_group is TargetGroup.WIND_GUST:
        targets = np.asarray([item.targets.wind_gust_max for item in ordered], dtype=float)
    else:
        targets = np.asarray([item.targets.weather_class.value for item in ordered], dtype=str)
    return SupervisedDataset(dates=dates, features=features, targets=targets)
