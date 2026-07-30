from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class InitialChampionDecisionType(StrEnum):
    APPROVED = "initial_champion_approved"
    REJECTED_QUALITY = "initial_champion_rejected_quality"
    REJECTED_BASELINE = "initial_champion_rejected_baseline"
    REJECTED_SMOKE_TEST = "initial_champion_rejected_smoke_test"
    REJECTED_INSUFFICIENT_HISTORY = "initial_champion_rejected_insufficient_history"


class PromotionDecisionType(StrEnum):
    APPROVED = "challenger_promoted"
    REJECTED_PRIMARY = "challenger_rejected_primary"
    REJECTED_SECONDARY = "challenger_rejected_secondary"
    REJECTED_UNCERTAINTY = "challenger_rejected_uncertainty"
    REJECTED_QUALITY = "challenger_rejected_quality"
    REJECTED_SMOKE_TEST = "challenger_rejected_smoke_test"


class RollbackDecisionType(StrEnum):
    ROLLED_BACK = "rollback_executed"
    RETAINED = "rollback_not_required"
    FROZEN_DEGRADED = "automatic_promotion_frozen_degraded"
    DEFERRED_QUALITY = "rollback_deferred_data_quality"
    REJECTED_SMOKE_TEST = "rollback_rejected_smoke_test"


@dataclass(frozen=True, slots=True)
class InitialChampionEvidence:
    sufficient_history: bool
    critical_quality_passed: bool
    contracts_passed: bool
    primary_metric: float
    naive_primary_metric: float
    higher_is_better: bool
    major_seasons_passed: bool
    probabilities_valid: bool
    artifact_loadable: bool
    signature_valid: bool
    fixture_inference_deterministic: bool
    api_loader_passed: bool


@dataclass(frozen=True, slots=True)
class InitialChampionDecision:
    decision_type: InitialChampionDecisionType
    approved: bool
    reason: str


@dataclass(frozen=True, slots=True)
class PromotionEvidence:
    primary_improvement: float
    secondary_degradation: float
    maximum_secondary_degradation: float
    confidence_interval_low: float
    require_positive_confidence_interval: bool
    seasonal_performance_passed: bool
    rare_class_performance_passed: bool
    data_quality_passed: bool
    artifact_loadable: bool
    signature_valid: bool
    fixture_inference_deterministic: bool


@dataclass(frozen=True, slots=True)
class LifecycleDecision:
    decision_type: PromotionDecisionType | RollbackDecisionType
    approved: bool
    reason: str


@dataclass(frozen=True, slots=True)
class RollbackEvidence:
    degraded_windows: int
    required_degraded_windows: int
    previous_champion_improvement: float
    minimum_improvement: float
    data_quality_passed: bool
    previous_artifact_loadable: bool
    previous_fixture_inference_passed: bool


def decide_initial_champion(evidence: InitialChampionEvidence) -> InitialChampionDecision:
    if not evidence.sufficient_history:
        return InitialChampionDecision(
            InitialChampionDecisionType.REJECTED_INSUFFICIENT_HISTORY,
            False,
            "Minimum eligible history is not available",
        )
    if (
        not evidence.critical_quality_passed
        or not evidence.contracts_passed
        or not evidence.major_seasons_passed
        or not isfinite(evidence.primary_metric)
        or not isfinite(evidence.naive_primary_metric)
        or not evidence.probabilities_valid
    ):
        return InitialChampionDecision(
            InitialChampionDecisionType.REJECTED_QUALITY,
            False,
            "Data, contract, metric, seasonal, or probability quality gate failed",
        )
    beats_naive = (
        evidence.primary_metric > evidence.naive_primary_metric
        if evidence.higher_is_better
        else evidence.primary_metric < evidence.naive_primary_metric
    )
    if not beats_naive:
        return InitialChampionDecision(
            InitialChampionDecisionType.REJECTED_BASELINE,
            False,
            "Candidate did not improve on the configured naive baseline",
        )
    if not all(
        (
            evidence.artifact_loadable,
            evidence.signature_valid,
            evidence.fixture_inference_deterministic,
            evidence.api_loader_passed,
        )
    ):
        return InitialChampionDecision(
            InitialChampionDecisionType.REJECTED_SMOKE_TEST,
            False,
            "Model loading, signature, deterministic inference, or API-loader gate failed",
        )
    return InitialChampionDecision(
        InitialChampionDecisionType.APPROVED,
        True,
        "All initial champion gates passed",
    )


def decide_promotion(evidence: PromotionEvidence) -> LifecycleDecision:
    if not evidence.data_quality_passed:
        return LifecycleDecision(
            PromotionDecisionType.REJECTED_QUALITY,
            False,
            "Critical data-quality gate failed",
        )
    if evidence.primary_improvement <= 0:
        return LifecycleDecision(
            PromotionDecisionType.REJECTED_PRIMARY,
            False,
            "Challenger did not improve the primary metric",
        )
    if (
        evidence.secondary_degradation > evidence.maximum_secondary_degradation
        or not evidence.seasonal_performance_passed
        or not evidence.rare_class_performance_passed
    ):
        return LifecycleDecision(
            PromotionDecisionType.REJECTED_SECONDARY,
            False,
            "Secondary, seasonal, or rare-class gate failed",
        )
    if evidence.require_positive_confidence_interval and evidence.confidence_interval_low <= 0:
        return LifecycleDecision(
            PromotionDecisionType.REJECTED_UNCERTAINTY,
            False,
            "Paired confidence interval includes no improvement",
        )
    if not all(
        (
            evidence.artifact_loadable,
            evidence.signature_valid,
            evidence.fixture_inference_deterministic,
        )
    ):
        return LifecycleDecision(
            PromotionDecisionType.REJECTED_SMOKE_TEST,
            False,
            "Registry loading, signature, or fixture inference gate failed",
        )
    return LifecycleDecision(
        PromotionDecisionType.APPROVED,
        True,
        "All challenger promotion gates passed",
    )


def decide_rollback(evidence: RollbackEvidence) -> LifecycleDecision:
    if evidence.degraded_windows < evidence.required_degraded_windows:
        return LifecycleDecision(
            RollbackDecisionType.RETAINED,
            False,
            "Configured number of degraded windows has not been reached",
        )
    if not evidence.data_quality_passed:
        return LifecycleDecision(
            RollbackDecisionType.DEFERRED_QUALITY,
            False,
            "Data quality is a plausible root cause",
        )
    if evidence.previous_champion_improvement <= evidence.minimum_improvement:
        return LifecycleDecision(
            RollbackDecisionType.FROZEN_DEGRADED,
            False,
            "No prior model is demonstrably better; automatic promotion is frozen",
        )
    if not (evidence.previous_artifact_loadable and evidence.previous_fixture_inference_passed):
        return LifecycleDecision(
            RollbackDecisionType.REJECTED_SMOKE_TEST,
            False,
            "Previous champion failed loading or inference smoke tests",
        )
    return LifecycleDecision(
        RollbackDecisionType.ROLLED_BACK,
        True,
        "Previous champion is better and all rollback gates passed",
    )
