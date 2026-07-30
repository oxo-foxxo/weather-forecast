from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from weather_platform.application.ports.model_decisions import ModelDecisionRepository
from weather_platform.application.ports.model_registry import ModelRegistry
from weather_platform.config.settings import PromotionSettings, RollbackSettings
from weather_platform.domain.model_lifecycle import (
    LifecycleDecision,
    PromotionEvidence,
    RollbackEvidence,
    decide_promotion,
    decide_rollback,
)
from weather_platform.modeling.evaluation.statistics import PairedComparison
from weather_platform.modeling.types import TargetGroup


@dataclass(frozen=True, slots=True)
class PromotionRequest:
    target_group: TargetGroup
    candidate_version: str
    primary_improvement: float
    secondary_degradation: float
    comparison: PairedComparison
    evaluation_start: date
    evaluation_end: date
    seasonal_performance_passed: bool
    rare_class_performance_passed: bool
    data_quality_passed: bool
    fixture: pd.DataFrame


class PromoteChallengerService:
    def __init__(
        self,
        *,
        registry: ModelRegistry,
        decisions: ModelDecisionRepository,
        settings: PromotionSettings,
    ) -> None:
        self._registry = registry
        self._decisions = decisions
        self._settings = settings

    def run(self, request: PromotionRequest) -> LifecycleDecision:
        model_name = request.target_group.registered_model_name
        candidate = self._registry.resolve_version(
            model_name=model_name,
            version=request.candidate_version,
        )
        champion = self._registry.resolve_alias(model_name=model_name, alias="champion")
        if champion is None:
            raise RuntimeError("Recurring promotion requires an existing champion")
        self._registry.assign_alias(
            model_name=model_name,
            alias="challenger",
            version=candidate.version,
        )
        smoke_passed = self._registry.verify_artifact(
            candidate,
            fixture=request.fixture,
        )
        maximum_secondary = (
            self._settings.maximum_secondary_classification_degradation
            if request.target_group is TargetGroup.CONDITION
            else self._settings.maximum_secondary_regression_degradation
        )
        decision = decide_promotion(
            PromotionEvidence(
                primary_improvement=(
                    request.primary_improvement - self._settings.minimum_primary_improvement
                ),
                secondary_degradation=request.secondary_degradation,
                maximum_secondary_degradation=maximum_secondary,
                confidence_interval_low=request.comparison.confidence_interval_low,
                require_positive_confidence_interval=self._settings.require_confidence_interval,
                seasonal_performance_passed=request.seasonal_performance_passed,
                rare_class_performance_passed=request.rare_class_performance_passed,
                data_quality_passed=request.data_quality_passed,
                artifact_loadable=smoke_passed,
                signature_valid=smoke_passed,
                fixture_inference_deterministic=smoke_passed,
            )
        )
        if decision.approved:
            self._registry.assign_alias(
                model_name=model_name,
                alias="previous_champion",
                version=champion.version,
            )
            self._registry.assign_alias(
                model_name=model_name,
                alias="champion",
                version=candidate.version,
            )
            self._registry.delete_alias(model_name=model_name, alias="challenger")
        self._decisions.save_decision(
            registered_model=model_name,
            candidate_version=candidate.version,
            current_champion_version=champion.version,
            decision_type=str(decision.decision_type),
            reason=decision.reason,
            evaluation_window_start=request.evaluation_start,
            evaluation_window_end=request.evaluation_end,
            metrics={
                "primary_improvement": request.primary_improvement,
                "secondary_degradation": request.secondary_degradation,
                "common_observations": float(request.comparison.observation_count),
            },
            confidence_interval={
                "low": request.comparison.confidence_interval_low,
                "high": request.comparison.confidence_interval_high,
            },
        )
        return decision


@dataclass(frozen=True, slots=True)
class RollbackRequest:
    target_group: TargetGroup
    degraded_windows: int
    previous_champion_improvement: float
    data_quality_passed: bool
    evaluation_start: date
    evaluation_end: date
    fixture: pd.DataFrame


class RollbackService:
    def __init__(
        self,
        *,
        registry: ModelRegistry,
        decisions: ModelDecisionRepository,
        settings: RollbackSettings,
    ) -> None:
        self._registry = registry
        self._decisions = decisions
        self._settings = settings

    def run(self, request: RollbackRequest) -> LifecycleDecision:
        model_name = request.target_group.registered_model_name
        champion = self._registry.resolve_alias(model_name=model_name, alias="champion")
        previous = self._registry.resolve_alias(
            model_name=model_name,
            alias="previous_champion",
        )
        if champion is None:
            raise RuntimeError("Champion alias is absent")
        smoke_passed = previous is not None and self._registry.verify_artifact(
            previous, fixture=request.fixture
        )
        decision = decide_rollback(
            RollbackEvidence(
                degraded_windows=request.degraded_windows,
                required_degraded_windows=self._settings.degraded_windows_required,
                previous_champion_improvement=request.previous_champion_improvement,
                minimum_improvement=self._settings.minimum_primary_improvement,
                data_quality_passed=request.data_quality_passed,
                previous_artifact_loadable=smoke_passed,
                previous_fixture_inference_passed=smoke_passed,
            )
        )
        if decision.approved and previous is not None:
            self._registry.assign_alias(
                model_name=model_name,
                alias="previous_champion",
                version=champion.version,
            )
            self._registry.assign_alias(
                model_name=model_name,
                alias="champion",
                version=previous.version,
            )
        self._decisions.save_decision(
            registered_model=model_name,
            candidate_version=previous.version if previous else None,
            current_champion_version=champion.version,
            decision_type=str(decision.decision_type),
            reason=decision.reason,
            evaluation_window_start=request.evaluation_start,
            evaluation_window_end=request.evaluation_end,
            metrics={
                "degraded_windows": float(request.degraded_windows),
                "previous_champion_improvement": request.previous_champion_improvement,
            },
        )
        return decision


class ManualPromoteService:
    def __init__(
        self,
        *,
        registry: ModelRegistry,
        decisions: ModelDecisionRepository,
    ) -> None:
        self._registry = registry
        self._decisions = decisions

    def run(
        self,
        *,
        target_group: TargetGroup,
        version: str,
        fixture: pd.DataFrame,
    ) -> None:
        model_name = target_group.registered_model_name
        candidate = self._registry.resolve_version(
            model_name=model_name,
            version=version,
        )
        champion = self._registry.resolve_alias(model_name=model_name, alias="champion")
        if not self._registry.verify_artifact(candidate, fixture=fixture):
            raise RuntimeError("Requested model version failed loading or inference smoke tests")
        if champion is not None:
            self._registry.assign_alias(
                model_name=model_name,
                alias="previous_champion",
                version=champion.version,
            )
        self._registry.assign_alias(
            model_name=model_name,
            alias="champion",
            version=candidate.version,
        )
        self._registry.delete_alias(model_name=model_name, alias="challenger")
        self._decisions.save_decision(
            registered_model=model_name,
            candidate_version=candidate.version,
            current_champion_version=champion.version if champion else None,
            decision_type="manual_promotion",
            reason="Explicit operator promotion after artifact smoke tests",
            evaluation_window_start=None,
            evaluation_window_end=None,
            metrics={},
        )
