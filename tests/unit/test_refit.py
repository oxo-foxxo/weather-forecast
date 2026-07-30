from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from weather_platform.application.ports.model_registry import RegisteredArtifact
from weather_platform.application.refit import RefitAndRegisterService
from weather_platform.config import load_settings
from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.evaluation.temporal import (
    DateWindow,
    EvaluationBoundaries,
)
from weather_platform.modeling.training.selection import HoldoutScore, SelectionResult
from weather_platform.modeling.types import ModelFamily, TargetGroup


@dataclass
class FakeRegistry:
    aliases: dict[str, str] = field(default_factory=dict)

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
        return RegisteredArtifact(
            target_group.registered_model_name,
            "1",
            "refit-run",
            f"models:/{target_group.registered_model_name}/1",
        )

    def verify_artifact(
        self,
        artifact: RegisteredArtifact,
        *,
        fixture: pd.DataFrame,
    ) -> bool:
        del artifact, fixture
        return True

    def assign_alias(self, *, model_name: str, alias: str, version: str) -> None:
        self.aliases[f"{model_name}@{alias}"] = version

    def resolve_alias(self, *, model_name: str, alias: str) -> RegisteredArtifact | None:
        del model_name, alias
        return None

    def resolve_version(self, *, model_name: str, version: str) -> RegisteredArtifact:
        return RegisteredArtifact(
            model_name,
            version,
            "run",
            f"models:/{model_name}/{version}",
        )

    def delete_alias(self, *, model_name: str, alias: str) -> None:
        del model_name, alias

    def load(self, model_uri: str) -> BaseEstimator:
        raise AssertionError(model_uri)


@dataclass
class FakeDecisions:
    types: list[str] = field(default_factory=list)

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
        self.types.append(decision_type)


def test_refit_registers_and_assigns_first_champion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    settings = load_settings()
    first = date(2025, 1, 1)
    dates = tuple(first + timedelta(days=index) for index in range(20))
    features = pd.DataFrame({"trend": np.arange(20, dtype=float)})
    dataset = SupervisedDataset(
        dates=dates,
        features=features,
        targets=np.arange(20, dtype=float),
    )
    selection = SelectionResult(
        target_group=TargetGroup.WIND_GUST,
        boundaries=EvaluationBoundaries(
            DateWindow(dates[0], dates[9]),
            DateWindow(dates[10], dates[-1]),
        ),
        folds=(),
        candidates=(),
        selected_family=ModelFamily.LINEAR,
        selected_parameters={"alpha": 1.0},
        holdout=HoldoutScore(1.0, {"mae": 1.0}, dates[10], dates[-1]),
        naive_holdout=HoldoutScore(2.0, {"mae": 2.0}, dates[10], dates[-1]),
        estimator=BaseEstimator(),
        dataset_fingerprint="a" * 64,
        input_example=features.head(),
        selection_run_id="selection-run",
    )
    registry = FakeRegistry()
    decisions = FakeDecisions()

    result = RefitAndRegisterService(
        registry=registry,
        decisions=decisions,
        modeling_settings=settings.modeling,
    ).run(
        selection=selection,
        full_dataset=dataset,
        bootstrap_run_id="bootstrap-run",
        critical_quality_passed=True,
    )

    assert result.decision.approved
    assert registry.aliases["moscow-weather-wind-gust@champion"] == "1"
    assert decisions.types == ["initial_champion_approved"]
