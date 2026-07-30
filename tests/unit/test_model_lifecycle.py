from __future__ import annotations

import math

from weather_platform.domain.model_lifecycle import (
    InitialChampionDecisionType,
    InitialChampionEvidence,
    decide_initial_champion,
)


def _evidence(
    *,
    primary_metric: float = 1.0,
    artifact_loadable: bool = True,
) -> InitialChampionEvidence:
    return InitialChampionEvidence(
        sufficient_history=True,
        critical_quality_passed=True,
        contracts_passed=True,
        primary_metric=primary_metric,
        naive_primary_metric=2.0,
        higher_is_better=False,
        major_seasons_passed=True,
        probabilities_valid=True,
        artifact_loadable=artifact_loadable,
        signature_valid=True,
        fixture_inference_deterministic=True,
        api_loader_passed=True,
    )


def test_initial_champion_is_approved_only_after_all_gates() -> None:
    decision = decide_initial_champion(_evidence())

    assert decision.approved
    assert decision.decision_type is InitialChampionDecisionType.APPROVED


def test_initial_champion_rejection_reasons_are_explicit() -> None:
    assert (
        decide_initial_champion(_evidence(primary_metric=3.0)).decision_type
        is InitialChampionDecisionType.REJECTED_BASELINE
    )
    assert (
        decide_initial_champion(_evidence(artifact_loadable=False)).decision_type
        is InitialChampionDecisionType.REJECTED_SMOKE_TEST
    )
    assert (
        decide_initial_champion(_evidence(primary_metric=math.nan)).decision_type
        is InitialChampionDecisionType.REJECTED_QUALITY
    )
