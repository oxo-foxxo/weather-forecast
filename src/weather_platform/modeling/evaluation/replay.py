from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
from sklearn.base import BaseEstimator

from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.models.candidates import build_candidate
from weather_platform.modeling.types import ModelFamily, TargetGroup


@dataclass(frozen=True, slots=True)
class ReplayPrediction:
    valid_date: date
    prediction: np.ndarray | float | str
    probabilities: np.ndarray | None
    classes: tuple[str, ...]
    replay_version: int


class OperationalReplayService:
    def __init__(self, *, random_seed: int, retrain_days: int = 7) -> None:
        if retrain_days < 1:
            raise ValueError("Replay retraining cadence must be positive")
        self._random_seed = random_seed
        self._retrain_days = retrain_days

    def run(
        self,
        dataset: SupervisedDataset,
        *,
        target_group: TargetGroup,
        family: ModelFamily,
        parameters: dict[str, float | int],
        start: date,
        end: date,
    ) -> tuple[ReplayPrediction, ...]:
        if end < start:
            raise ValueError("Replay interval is invalid")
        estimator: BaseEstimator | None = None
        version = 0
        predictions: list[ReplayPrediction] = []
        valid_date = start
        while valid_date <= end:
            offset = (valid_date - start).days
            if estimator is None or offset % self._retrain_days == 0:
                training_end = valid_date - timedelta(days=1)
                training = dataset.select(start=dataset.dates[0], end=training_end)
                estimator = build_candidate(
                    target_group=target_group,
                    family=family,
                    parameters=parameters,
                    random_seed=self._random_seed,
                )
                estimator.fit(training.features, training.targets)
                version += 1
            row = dataset.select(start=valid_date, end=valid_date)
            raw = estimator.predict(row.features)[0]
            prediction: np.ndarray | float | str
            if isinstance(raw, np.ndarray):
                prediction = raw
            elif target_group is TargetGroup.CONDITION:
                prediction = str(raw)
            else:
                prediction = float(raw)
            predictions.append(
                ReplayPrediction(
                    valid_date=valid_date,
                    prediction=prediction,
                    probabilities=(
                        np.asarray(estimator.predict_proba(row.features)[0], dtype=float)
                        if target_group is TargetGroup.CONDITION
                        else None
                    ),
                    classes=(
                        tuple(str(item) for item in estimator.classes_)
                        if target_group is TargetGroup.CONDITION
                        else ()
                    ),
                    replay_version=version,
                )
            )
            valid_date += timedelta(days=1)
        return tuple(predictions)
