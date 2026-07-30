from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from enum import StrEnum
from typing import Protocol

import numpy as np

from weather_platform.config.settings import AppSettings
from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.evaluation.metrics import (
    classification_metrics,
    regression_metrics,
    temperature_metrics,
)
from weather_platform.modeling.evaluation.replay import OperationalReplayService
from weather_platform.modeling.training.selection import CONDITION_LABELS, SelectionResult
from weather_platform.modeling.types import TargetGroup


class ReplayMode(StrEnum):
    FAST = "fast"
    FULL = "full"


@dataclass(frozen=True, slots=True)
class ReplayReport:
    target_group: TargetGroup
    mode: ReplayMode
    start_date: date
    end_date: date
    observations: int
    model_versions: int
    metrics: dict[str, float]
    run_id: str | None = None


class ReplayTracker(Protocol):
    def log_replay(
        self,
        report: ReplayReport,
        *,
        dataset_fingerprint: str,
        selection_run_id: str | None,
    ) -> str | None: ...


class EvaluateOperationalReplayService:
    def __init__(
        self,
        settings: AppSettings,
        *,
        tracker: ReplayTracker | None = None,
    ) -> None:
        self._settings = settings
        self._tracker = tracker

    def run(
        self,
        dataset: SupervisedDataset,
        *,
        selection: SelectionResult,
        mode: ReplayMode,
    ) -> ReplayReport:
        full_start = selection.boundaries.holdout.start
        end = selection.boundaries.holdout.end
        start = max(full_start, end - timedelta(days=29)) if mode is ReplayMode.FAST else full_start
        predictions = OperationalReplayService(
            random_seed=self._settings.modeling.random_seed,
            retrain_days=7,
        ).run(
            dataset,
            target_group=selection.target_group,
            family=selection.selected_family,
            parameters=selection.selected_parameters,
            start=start,
            end=end,
        )
        actual = dataset.select(start=start, end=end).targets
        predicted = np.asarray([item.prediction for item in predictions])
        if selection.target_group is TargetGroup.TEMPERATURE:
            weights = self._settings.modeling.temperature_weights
            metrics = temperature_metrics(
                actual,
                predicted,
                weights=(weights.minimum, weights.mean, weights.maximum),
            ).as_dict()
        elif selection.target_group is TargetGroup.WIND_GUST:
            metrics = regression_metrics(
                actual,
                predicted,
                upper_actual_quantile=self._settings.modeling.wind_upper_quantile,
            ).as_dict()
        else:
            probabilities = np.vstack(
                [
                    np.asarray(
                        [
                            dict(
                                zip(
                                    item.classes,
                                    item.probabilities,
                                    strict=True,
                                )
                            ).get(label, 0.0)
                            for label in CONDITION_LABELS
                        ],
                        dtype=float,
                    )
                    for item in predictions
                    if item.probabilities is not None
                ]
            )
            metrics = classification_metrics(
                actual,
                predicted,
                probabilities,
                labels=CONDITION_LABELS,
            ).as_dict()
        report = ReplayReport(
            target_group=selection.target_group,
            mode=mode,
            start_date=start,
            end_date=end,
            observations=len(predictions),
            model_versions=max(item.replay_version for item in predictions),
            metrics=metrics,
        )
        if self._tracker is None:
            return report
        return replace(
            report,
            run_id=self._tracker.log_replay(
                report,
                dataset_fingerprint=selection.dataset_fingerprint,
                selection_run_id=selection.selection_run_id,
            ),
        )
