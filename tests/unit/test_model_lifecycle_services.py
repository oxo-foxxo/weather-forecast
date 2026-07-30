from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from weather_platform.application.model_lifecycle import (
    ManualPromoteService,
    PromoteChallengerService,
    PromotionRequest,
    RollbackRequest,
    RollbackService,
)
from weather_platform.application.ports.model_registry import RegisteredArtifact
from weather_platform.config import load_settings
from weather_platform.modeling.evaluation.statistics import PairedComparison
from weather_platform.modeling.types import TargetGroup


@dataclass
class FakeRegistry:
    aliases: dict[str, str] = field(
        default_factory=lambda: {
            "champion": "1",
            "previous_champion": "0",
        }
    )
    verified: bool = True

    def resolve_version(self, *, model_name: str, version: str) -> RegisteredArtifact:
        return RegisteredArtifact(
            model_name, version, f"run-{version}", f"models:/{model_name}/{version}"
        )

    def log_and_register_refit(
        self,
        *,
        target_group: TargetGroup,
        estimator: BaseEstimator,
        input_example: pd.DataFrame,
        selection_run_id: str | None,
        evaluation_dataset_fingerprint: str,
        refit_dataset_fingerprint: str,
        bootstrap_run_id: str,
        frozen_configuration: dict[str, str | float | int],
    ) -> RegisteredArtifact:
        del (
            estimator,
            input_example,
            selection_run_id,
            evaluation_dataset_fingerprint,
            refit_dataset_fingerprint,
            bootstrap_run_id,
            frozen_configuration,
        )
        return self.resolve_version(
            model_name=target_group.registered_model_name,
            version="new",
        )

    def resolve_alias(self, *, model_name: str, alias: str) -> RegisteredArtifact | None:
        version = self.aliases.get(alias)
        return self.resolve_version(model_name=model_name, version=version) if version else None

    def assign_alias(self, *, model_name: str, alias: str, version: str) -> None:
        del model_name
        self.aliases[alias] = version

    def delete_alias(self, *, model_name: str, alias: str) -> None:
        del model_name
        self.aliases.pop(alias, None)

    def verify_artifact(
        self,
        artifact: RegisteredArtifact,
        *,
        fixture: pd.DataFrame,
    ) -> bool:
        del artifact, fixture
        return self.verified

    def load(self, model_uri: str) -> BaseEstimator:
        raise AssertionError(model_uri)


@dataclass
class FakeDecisions:
    decision_types: list[str] = field(default_factory=list)

    def save_decision(
        self,
        *,
        registered_model: str,
        candidate_version: str | None,
        current_champion_version: str | None,
        decision_type: str,
        reason: str,
        evaluation_window_start: date | None,
        evaluation_window_end: date | None,
        metrics: dict[str, float],
        confidence_interval: dict[str, float] | None = None,
    ) -> None:
        del (
            registered_model,
            candidate_version,
            current_champion_version,
            reason,
            evaluation_window_start,
            evaluation_window_end,
            metrics,
            confidence_interval,
        )
        self.decision_types.append(decision_type)


def test_challenger_promotion_moves_aliases_atomically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    settings = load_settings()
    registry = FakeRegistry()
    decisions = FakeDecisions()

    decision = PromoteChallengerService(
        registry=registry,
        decisions=decisions,
        settings=settings.promotion,
    ).run(
        PromotionRequest(
            target_group=TargetGroup.WIND_GUST,
            candidate_version="2",
            primary_improvement=0.2,
            secondary_degradation=0.0,
            comparison=PairedComparison(0.2, 0.1, 0.3, 100, 7, 100),
            evaluation_start=date(2025, 1, 1),
            evaluation_end=date(2025, 4, 10),
            seasonal_performance_passed=True,
            rare_class_performance_passed=True,
            data_quality_passed=True,
            fixture=pd.DataFrame({"feature": [1.0]}),
        )
    )

    assert decision.approved
    assert registry.aliases == {"champion": "2", "previous_champion": "1"}
    assert decisions.decision_types == ["challenger_promoted"]


def test_rollback_restores_previous_champion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    settings = load_settings()
    registry = FakeRegistry()
    decisions = FakeDecisions()

    decision = RollbackService(
        registry=registry,
        decisions=decisions,
        settings=settings.rollback,
    ).run(
        RollbackRequest(
            target_group=TargetGroup.TEMPERATURE,
            degraded_windows=settings.rollback.degraded_windows_required,
            previous_champion_improvement=0.5,
            data_quality_passed=True,
            evaluation_start=date(2025, 1, 1),
            evaluation_end=date(2025, 1, 31),
            fixture=pd.DataFrame({"feature": [1.0]}),
        )
    )

    assert decision.approved
    assert registry.aliases == {"champion": "0", "previous_champion": "1"}
    assert decisions.decision_types == ["rollback_executed"]


def test_manual_promotion_requires_artifact_smoke_test() -> None:
    registry = FakeRegistry(verified=False)
    with pytest.raises(RuntimeError, match="smoke"):
        ManualPromoteService(
            registry=registry,
            decisions=FakeDecisions(),
        ).run(
            target_group=TargetGroup.CONDITION,
            version="3",
            fixture=pd.DataFrame({"feature": [1.0]}),
        )
