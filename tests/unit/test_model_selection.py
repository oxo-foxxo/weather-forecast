from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from weather_platform.config import load_settings
from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.training.selection import ModelSelectionService
from weather_platform.modeling.types import ModelFamily, TargetGroup


def test_selection_keeps_holdout_out_of_tuning(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    settings = load_settings()
    first = date(2025, 1, 1)
    days = 90
    dates = tuple(first + timedelta(days=index) for index in range(days))
    values = np.arange(days, dtype=float)
    dataset = SupervisedDataset(
        dates=dates,
        features=pd.DataFrame(
            {
                "trend": values,
                "season": ["winter"] * days,
            }
        ),
        targets=values * 0.5 + 3,
    )

    result = ModelSelectionService(
        forecast_settings=settings.forecast,
        modeling_settings=settings.modeling,
    ).run(dataset, target_group=TargetGroup.WIND_GUST)

    assert result.selected_family is ModelFamily.LINEAR
    assert result.boundaries.pre_holdout.end < result.boundaries.holdout.start
    assert all(fold.validation.end <= result.boundaries.pre_holdout.end for fold in result.folds)
    assert np.isfinite(result.holdout.primary)
    assert len(result.dataset_fingerprint) == 64
