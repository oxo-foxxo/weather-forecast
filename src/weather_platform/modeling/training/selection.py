from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from statistics import fmean
from typing import Protocol

import numpy as np
import optuna
import pandas as pd
from sklearn.base import BaseEstimator

from weather_platform.config.settings import ForecastSettings, ModelingSettings
from weather_platform.domain.weather import WeatherClass
from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.evaluation.metrics import (
    classification_metrics,
    regression_metrics,
    temperature_metrics,
)
from weather_platform.modeling.evaluation.temporal import (
    EvaluationBoundaries,
    TemporalFold,
    expanding_window_folds,
    resolve_evaluation_boundaries,
)
from weather_platform.modeling.models.baselines import BaselineKind, HistoricalBaseline
from weather_platform.modeling.models.candidates import build_candidate, candidate_parameters
from weather_platform.modeling.types import ModelFamily, TargetGroup

CONDITION_LABELS = tuple(item.value for item in WeatherClass)


class SelectionTracker(Protocol):
    def log_selection(self, result: SelectionResult) -> str | None: ...


@dataclass(frozen=True, slots=True)
class FoldScore:
    fold: int
    primary: float
    metrics: dict[str, float]


@dataclass(frozen=True, slots=True)
class CandidateScore:
    family: ModelFamily
    parameters: dict[str, float | int]
    folds: tuple[FoldScore, ...]

    @property
    def aggregate_primary(self) -> float:
        return fmean(item.primary for item in self.folds)


@dataclass(frozen=True, slots=True)
class HoldoutScore:
    primary: float
    metrics: dict[str, float]
    start: date
    end: date


@dataclass(frozen=True, slots=True)
class SelectionResult:
    target_group: TargetGroup
    boundaries: EvaluationBoundaries
    folds: tuple[TemporalFold, ...]
    candidates: tuple[CandidateScore, ...]
    selected_family: ModelFamily
    selected_parameters: dict[str, float | int]
    holdout: HoldoutScore
    naive_holdout: HoldoutScore
    estimator: BaseEstimator
    dataset_fingerprint: str
    input_example: pd.DataFrame
    selection_run_id: str | None = None

    @property
    def beats_naive(self) -> bool:
        if self.target_group is TargetGroup.CONDITION:
            return self.holdout.primary > self.naive_holdout.primary
        return self.holdout.primary < self.naive_holdout.primary


class ModelSelectionService:
    def __init__(
        self,
        *,
        forecast_settings: ForecastSettings,
        modeling_settings: ModelingSettings,
        tracker: SelectionTracker | None = None,
    ) -> None:
        self._forecast = forecast_settings
        self._modeling = modeling_settings
        self._tracker = tracker

    def run(
        self,
        dataset: SupervisedDataset,
        *,
        target_group: TargetGroup,
    ) -> SelectionResult:
        boundaries = resolve_evaluation_boundaries(
            first_date=dataset.dates[0],
            data_end=dataset.dates[-1],
            holdout_days=self._forecast.holdout_days,
        )
        folds = expanding_window_folds(
            first_date=boundaries.pre_holdout.start,
            pre_holdout_end=boundaries.pre_holdout.end,
            splits=self._modeling.cv_splits,
            minimum_train_days=self._modeling.minimum_train_days,
            validation_days=self._modeling.validation_days,
        )
        candidates = tuple(
            self._tune_family(
                dataset, target_group=target_group, family=ModelFamily(name), folds=folds
            )
            for name in self._modeling.enabled_candidates
        )
        selected = (
            max(candidates, key=lambda item: item.aggregate_primary)
            if target_group is TargetGroup.CONDITION
            else min(candidates, key=lambda item: item.aggregate_primary)
        )
        train = dataset.select(
            start=boundaries.pre_holdout.start,
            end=boundaries.pre_holdout.end,
        )
        holdout = dataset.select(start=boundaries.holdout.start, end=boundaries.holdout.end)
        estimator = build_candidate(
            target_group=target_group,
            family=selected.family,
            parameters=selected.parameters,
            random_seed=self._modeling.random_seed,
        )
        estimator.fit(train.features, train.targets)
        holdout_score = self._score(
            target_group,
            holdout.targets,
            estimator.predict(holdout.features),
            self._probabilities(estimator, holdout.features, target_group),
            start=boundaries.holdout.start,
            end=boundaries.holdout.end,
        )
        naive = HistoricalBaseline(
            kind=BaselineKind.WEEKDAY_NAIVE,
            target_group=target_group,
        ).fit(dataset)
        naive_predictions = naive.predict(holdout.dates)
        naive_score = self._score(
            target_group,
            holdout.targets,
            naive_predictions,
            naive.predict_proba(holdout.dates, labels=CONDITION_LABELS)
            if target_group is TargetGroup.CONDITION
            else None,
            start=boundaries.holdout.start,
            end=boundaries.holdout.end,
        )
        result = SelectionResult(
            target_group=target_group,
            boundaries=boundaries,
            folds=folds,
            candidates=candidates,
            selected_family=selected.family,
            selected_parameters=selected.parameters,
            holdout=holdout_score,
            naive_holdout=naive_score,
            estimator=estimator,
            dataset_fingerprint=_dataset_fingerprint(dataset),
            input_example=holdout.features.head(5),
        )
        if self._tracker is None:
            return result
        run_id = self._tracker.log_selection(result)
        return SelectionResult(
            target_group=result.target_group,
            boundaries=result.boundaries,
            folds=result.folds,
            candidates=result.candidates,
            selected_family=result.selected_family,
            selected_parameters=result.selected_parameters,
            holdout=result.holdout,
            naive_holdout=result.naive_holdout,
            estimator=result.estimator,
            dataset_fingerprint=result.dataset_fingerprint,
            input_example=result.input_example,
            selection_run_id=run_id,
        )

    def _tune_family(
        self,
        dataset: SupervisedDataset,
        *,
        target_group: TargetGroup,
        family: ModelFamily,
        folds: tuple[TemporalFold, ...],
    ) -> CandidateScore:
        def objective(trial: optuna.Trial) -> float:
            parameters = candidate_parameters(
                family,
                trial,
                self._modeling.search_spaces,
            )
            scores = self._fold_scores(
                dataset,
                target_group=target_group,
                family=family,
                parameters=parameters,
                folds=folds,
            )
            trial.set_user_attr("fold_metrics", [item.metrics for item in scores])
            value = fmean(item.primary for item in scores)
            return -value if target_group is TargetGroup.CONDITION else value

        sampler = optuna.samplers.TPESampler(seed=self._modeling.random_seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)
        study.optimize(
            objective,
            n_trials=self._modeling.optuna_trials,
            timeout=self._modeling.optuna_timeout_seconds,
            catch=(ValueError, RuntimeError),
        )
        if not study.best_trial:
            raise RuntimeError(f"No successful trials for {family}")
        parameters = {
            key: value
            for key, value in study.best_trial.params.items()
            if isinstance(value, int | float)
        }
        scores = self._fold_scores(
            dataset,
            target_group=target_group,
            family=family,
            parameters=parameters,
            folds=folds,
        )
        return CandidateScore(family=family, parameters=parameters, folds=scores)

    def _fold_scores(
        self,
        dataset: SupervisedDataset,
        *,
        target_group: TargetGroup,
        family: ModelFamily,
        parameters: dict[str, float | int],
        folds: tuple[TemporalFold, ...],
    ) -> tuple[FoldScore, ...]:
        results: list[FoldScore] = []
        for fold in folds:
            train = dataset.select(start=fold.train.start, end=fold.train.end)
            validation = dataset.select(
                start=fold.validation.start,
                end=fold.validation.end,
            )
            estimator = build_candidate(
                target_group=target_group,
                family=family,
                parameters=parameters,
                random_seed=self._modeling.random_seed,
            )
            estimator.fit(train.features, train.targets)
            score = self._score(
                target_group,
                validation.targets,
                estimator.predict(validation.features),
                self._probabilities(estimator, validation.features, target_group),
                start=fold.validation.start,
                end=fold.validation.end,
            )
            results.append(FoldScore(fold=fold.index, primary=score.primary, metrics=score.metrics))
        return tuple(results)

    def _score(
        self,
        target_group: TargetGroup,
        actual: np.ndarray,
        predicted: np.ndarray,
        probabilities: np.ndarray | None,
        *,
        start: date,
        end: date,
    ) -> HoldoutScore:
        if target_group is TargetGroup.TEMPERATURE:
            weights = self._modeling.temperature_weights
            temperature_result = temperature_metrics(
                actual,
                predicted,
                weights=(weights.minimum, weights.mean, weights.maximum),
            )
            return HoldoutScore(
                temperature_result.score,
                temperature_result.as_dict(),
                start,
                end,
            )
        if target_group is TargetGroup.WIND_GUST:
            regression_result = regression_metrics(
                actual,
                predicted,
                upper_actual_quantile=self._modeling.wind_upper_quantile,
            )
            return HoldoutScore(
                regression_result.mae,
                regression_result.as_dict(),
                start,
                end,
            )
        if probabilities is None:
            raise ValueError("Condition evaluation requires probabilities")
        classification_result = classification_metrics(
            actual,
            predicted,
            probabilities,
            labels=CONDITION_LABELS,
        )
        return HoldoutScore(
            classification_result.macro_f1,
            classification_result.as_dict(),
            start,
            end,
        )

    @staticmethod
    def _probabilities(
        estimator: BaseEstimator,
        features: object,
        target_group: TargetGroup,
    ) -> np.ndarray | None:
        if target_group is not TargetGroup.CONDITION:
            return None
        raw = np.asarray(estimator.predict_proba(features), dtype=float)
        classes = tuple(str(item) for item in estimator.classes_)
        aligned = np.zeros((raw.shape[0], len(CONDITION_LABELS)), dtype=float)
        indexes = {label: index for index, label in enumerate(CONDITION_LABELS)}
        for source_index, label in enumerate(classes):
            aligned[:, indexes[label]] = raw[:, source_index]
        return aligned


def _dataset_fingerprint(dataset: SupervisedDataset) -> str:
    manifest = {
        "dates": [item.isoformat() for item in dataset.dates],
        "columns": list(dataset.features.columns),
        "features": dataset.features.to_dict(orient="split")["data"],
        "targets": dataset.targets.tolist(),
    }
    return sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
