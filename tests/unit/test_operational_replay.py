from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from weather_platform.application.replay import EvaluateOperationalReplayService, ReplayMode
from weather_platform.config import load_settings
from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.evaluation.replay import OperationalReplayService
from weather_platform.modeling.evaluation.temporal import DateWindow, EvaluationBoundaries
from weather_platform.modeling.training.selection import HoldoutScore, SelectionResult
from weather_platform.modeling.types import ModelFamily, TargetGroup


def _selection(dataset: SupervisedDataset) -> SelectionResult:
    return SelectionResult(
        target_group=TargetGroup.WIND_GUST,
        boundaries=EvaluationBoundaries(
            DateWindow(dataset.dates[0], dataset.dates[-31]),
            DateWindow(dataset.dates[-30], dataset.dates[-1]),
        ),
        folds=(),
        candidates=(),
        selected_family=ModelFamily.LINEAR,
        selected_parameters={"alpha": 0.1},
        holdout=HoldoutScore(1.0, {"mae": 1.0}, dataset.dates[-30], dataset.dates[-1]),
        naive_holdout=HoldoutScore(2.0, {"mae": 2.0}, dataset.dates[-30], dataset.dates[-1]),
        estimator=BaseEstimator(),
        dataset_fingerprint="a" * 64,
        input_example=dataset.features.head(),
    )


def test_replay_retrains_without_using_current_day_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    settings = load_settings()
    start = date(2025, 1, 1)
    dates = tuple(start + timedelta(days=index) for index in range(70))
    trend = np.arange(70, dtype=float)
    dataset = SupervisedDataset(
        dates=dates,
        features=pd.DataFrame({"trend": trend, "season": ["winter"] * 70}),
        targets=trend * 0.25 + 4,
    )

    report = EvaluateOperationalReplayService(settings).run(
        dataset,
        selection=_selection(dataset),
        mode=ReplayMode.FULL,
    )

    assert report.observations == 30
    assert report.model_versions == 5
    assert report.metrics["mae"] < 1


def test_replay_rejects_invalid_interval() -> None:
    start = date(2025, 1, 1)
    dataset = SupervisedDataset(
        dates=(start,),
        features=pd.DataFrame({"trend": [0.0]}),
        targets=np.asarray([0.0]),
    )

    with pytest.raises(ValueError, match="interval"):
        OperationalReplayService(random_seed=1).run(
            dataset,
            target_group=TargetGroup.WIND_GUST,
            family=ModelFamily.LINEAR,
            parameters={},
            start=start + timedelta(days=1),
            end=start,
        )
