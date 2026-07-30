from __future__ import annotations

from weather_platform.domain.model_lifecycle import (
    PromotionDecisionType,
    PromotionEvidence,
    RollbackDecisionType,
    RollbackEvidence,
    decide_promotion,
    decide_rollback,
)


def test_promotion_requires_primary_secondary_uncertainty_and_smoke_gates() -> None:
    approved = decide_promotion(
        PromotionEvidence(
            primary_improvement=0.2,
            secondary_degradation=0.0,
            maximum_secondary_degradation=0.05,
            confidence_interval_low=0.01,
            require_positive_confidence_interval=True,
            seasonal_performance_passed=True,
            rare_class_performance_passed=True,
            data_quality_passed=True,
            artifact_loadable=True,
            signature_valid=True,
            fixture_inference_deterministic=True,
        )
    )
    uncertain = decide_promotion(
        PromotionEvidence(
            primary_improvement=0.2,
            secondary_degradation=0.0,
            maximum_secondary_degradation=0.05,
            confidence_interval_low=-0.01,
            require_positive_confidence_interval=True,
            seasonal_performance_passed=True,
            rare_class_performance_passed=True,
            data_quality_passed=True,
            artifact_loadable=True,
            signature_valid=True,
            fixture_inference_deterministic=True,
        )
    )

    assert approved.approved
    assert approved.decision_type is PromotionDecisionType.APPROVED
    assert uncertain.decision_type is PromotionDecisionType.REJECTED_UNCERTAINTY


def test_rollback_freezes_promotion_when_previous_model_is_not_better() -> None:
    decision = decide_rollback(
        RollbackEvidence(
            degraded_windows=3,
            required_degraded_windows=3,
            previous_champion_improvement=0.0,
            minimum_improvement=0.0,
            data_quality_passed=True,
            previous_artifact_loadable=True,
            previous_fixture_inference_passed=True,
        )
    )

    assert not decision.approved
    assert decision.decision_type is RollbackDecisionType.FROZEN_DEGRADED


def test_rollback_is_not_triggered_after_one_bad_window() -> None:
    decision = decide_rollback(
        RollbackEvidence(
            degraded_windows=1,
            required_degraded_windows=3,
            previous_champion_improvement=1.0,
            minimum_improvement=0.0,
            data_quality_passed=True,
            previous_artifact_loadable=True,
            previous_fixture_inference_passed=True,
        )
    )

    assert decision.decision_type is RollbackDecisionType.RETAINED
