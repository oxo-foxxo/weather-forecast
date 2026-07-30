from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from weather_platform.application.model_lifecycle import (
    PromoteChallengerService,
    PromotionRequest,
)
from weather_platform.application.ports.model_decisions import ModelDecisionRepository
from weather_platform.application.ports.model_registry import ModelRegistry, RegisteredArtifact
from weather_platform.config.settings import AppSettings
from weather_platform.domain.model_lifecycle import LifecycleDecision
from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.evaluation.statistics import moving_block_bootstrap
from weather_platform.modeling.models.candidates import build_candidate
from weather_platform.modeling.training.selection import (
    CONDITION_LABELS,
    ModelSelectionService,
    SelectionTracker,
)
from weather_platform.modeling.types import TargetGroup


@dataclass(frozen=True, slots=True)
class ChallengerTrainingResult:
    artifact: RegisteredArtifact
    decision: LifecycleDecision
    primary_improvement: float


class TrainChallengerService:
    def __init__(
        self,
        *,
        settings: AppSettings,
        registry: ModelRegistry,
        decisions: ModelDecisionRepository,
        tracker: SelectionTracker,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._decisions = decisions
        self._tracker = tracker

    def run(
        self,
        *,
        dataset: SupervisedDataset,
        target_group: TargetGroup,
        bootstrap_run_id: str,
        data_quality_passed: bool,
    ) -> ChallengerTrainingResult:
        selection = ModelSelectionService(
            forecast_settings=self._settings.forecast,
            modeling_settings=self._settings.modeling,
            tracker=self._tracker,
        ).run(dataset, target_group=target_group)
        champion_artifact = self._registry.resolve_alias(
            model_name=target_group.registered_model_name,
            alias="champion",
        )
        if champion_artifact is None:
            raise RuntimeError("Recurring training requires an existing champion")
        holdout = dataset.select(
            start=selection.boundaries.holdout.start,
            end=selection.boundaries.holdout.end,
        )
        champion = self._registry.load(champion_artifact.model_uri)
        champion_predictions = np.asarray(champion.predict(holdout.features))
        candidate_predictions = np.asarray(selection.estimator.predict(holdout.features))
        champion_losses, candidate_losses, primary_improvement, secondary_degradation = (
            _paired_scores(
                target_group,
                holdout.targets,
                champion_predictions,
                candidate_predictions,
                temperature_weights=(
                    self._settings.modeling.temperature_weights.minimum,
                    self._settings.modeling.temperature_weights.mean,
                    self._settings.modeling.temperature_weights.maximum,
                ),
            )
        )
        comparison = moving_block_bootstrap(
            champion_losses,
            candidate_losses,
            block_length=min(
                self._settings.modeling.moving_block_length,
                len(champion_losses),
            ),
            samples=self._settings.modeling.moving_block_samples,
            confidence_level=self._settings.promotion.confidence_level,
            random_seed=self._settings.modeling.random_seed,
        )
        refit_estimator = build_candidate(
            target_group=target_group,
            family=selection.selected_family,
            parameters=selection.selected_parameters,
            random_seed=self._settings.modeling.random_seed,
        )
        refit_estimator.fit(dataset.features, dataset.targets)
        refit_fingerprint = sha256(
            (
                selection.dataset_fingerprint
                + dataset.dates[0].isoformat()
                + dataset.dates[-1].isoformat()
            ).encode()
        ).hexdigest()
        artifact = self._registry.log_and_register_refit(
            target_group=target_group,
            estimator=refit_estimator,
            input_example=dataset.features.tail(5),
            selection_run_id=selection.selection_run_id,
            evaluation_dataset_fingerprint=selection.dataset_fingerprint,
            refit_dataset_fingerprint=refit_fingerprint,
            bootstrap_run_id=bootstrap_run_id,
            frozen_configuration={
                "target_group": target_group.value,
                "family": selection.selected_family.value,
                **selection.selected_parameters,
            },
        )
        decision = PromoteChallengerService(
            registry=self._registry,
            decisions=self._decisions,
            settings=self._settings.promotion,
        ).run(
            PromotionRequest(
                target_group=target_group,
                candidate_version=artifact.version,
                primary_improvement=primary_improvement,
                secondary_degradation=secondary_degradation,
                comparison=comparison,
                evaluation_start=selection.holdout.start,
                evaluation_end=selection.holdout.end,
                seasonal_performance_passed=_seasonal_gate(
                    holdout.dates,
                    champion_losses,
                    candidate_losses,
                ),
                rare_class_performance_passed=True,
                data_quality_passed=data_quality_passed,
                fixture=dataset.features.tail(5),
            )
        )
        return ChallengerTrainingResult(
            artifact=artifact,
            decision=decision,
            primary_improvement=primary_improvement,
        )


def _paired_scores(
    target_group: TargetGroup,
    actual: np.ndarray,
    champion: np.ndarray,
    candidate: np.ndarray,
    *,
    temperature_weights: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, float, float]:
    if target_group is TargetGroup.TEMPERATURE:
        weights = np.asarray(temperature_weights)
        champion_losses = np.abs(champion.astype(float) - actual.astype(float)) @ weights
        candidate_losses = np.abs(candidate.astype(float) - actual.astype(float)) @ weights
        return _regression_comparison(champion_losses, candidate_losses)
    if target_group is TargetGroup.WIND_GUST:
        champion_losses = np.abs(champion.astype(float) - actual.astype(float))
        candidate_losses = np.abs(candidate.astype(float) - actual.astype(float))
        return _regression_comparison(champion_losses, candidate_losses)
    actual_labels = actual.astype(str)
    champion_labels = champion.astype(str)
    candidate_labels = candidate.astype(str)
    champion_losses = (champion_labels != actual_labels).astype(float)
    candidate_losses = (candidate_labels != actual_labels).astype(float)
    champion_primary = f1_score(
        actual_labels,
        champion_labels,
        labels=CONDITION_LABELS,
        average="macro",
        zero_division=0,
    )
    candidate_primary = f1_score(
        actual_labels,
        candidate_labels,
        labels=CONDITION_LABELS,
        average="macro",
        zero_division=0,
    )
    champion_secondary = balanced_accuracy_score(actual_labels, champion_labels)
    candidate_secondary = balanced_accuracy_score(actual_labels, candidate_labels)
    return (
        champion_losses,
        candidate_losses,
        float(candidate_primary - champion_primary),
        float(champion_secondary - candidate_secondary),
    )


def _regression_comparison(
    champion_losses: np.ndarray,
    candidate_losses: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    champion_mae = float(np.mean(champion_losses))
    candidate_mae = float(np.mean(candidate_losses))
    champion_rmse = float(np.mean(champion_losses**2) ** 0.5)
    candidate_rmse = float(np.mean(candidate_losses**2) ** 0.5)
    relative_rmse_degradation = (
        (candidate_rmse - champion_rmse) / champion_rmse if champion_rmse > 0 else candidate_rmse
    )
    return (
        champion_losses,
        candidate_losses,
        champion_mae - candidate_mae,
        relative_rmse_degradation,
    )


def _seasonal_gate(
    dates: tuple[date, ...],
    champion_losses: np.ndarray,
    candidate_losses: np.ndarray,
) -> bool:
    seasons = {
        "winter": {12, 1, 2},
        "spring": {3, 4, 5},
        "summer": {6, 7, 8},
        "autumn": {9, 10, 11},
    }
    for months in seasons.values():
        indexes = [index for index, valid_date in enumerate(dates) if valid_date.month in months]
        if not indexes:
            continue
        champion_mean = float(np.mean(champion_losses[indexes]))
        candidate_mean = float(np.mean(candidate_losses[indexes]))
        if candidate_mean > champion_mean * 1.2 + 1e-9:
            return False
    return True
