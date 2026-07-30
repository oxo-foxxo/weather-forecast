from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.models.baselines import BaselineKind, HistoricalBaseline
from weather_platform.modeling.types import TargetGroup


def test_weekday_and_rolling_baselines_use_only_prior_targets() -> None:
    first = date(2026, 1, 1)
    dates = tuple(first + timedelta(days=index) for index in range(10))
    dataset = SupervisedDataset(
        dates=dates,
        features=pd.DataFrame({"value": range(10)}),
        targets=np.arange(10, dtype=float),
    )

    weekday = HistoricalBaseline(
        kind=BaselineKind.WEEKDAY_NAIVE,
        target_group=TargetGroup.WIND_GUST,
    ).fit(dataset)
    rolling = HistoricalBaseline(
        kind=BaselineKind.ROLLING,
        target_group=TargetGroup.WIND_GUST,
        rolling_days=3,
    ).fit(dataset)

    assert weekday.predict((dates[9],))[0] == 2.0
    assert rolling.predict((dates[9],))[0] == 7.0


def test_majority_baseline_has_deterministic_tie_break() -> None:
    first = date(2026, 1, 1)
    dataset = SupervisedDataset(
        dates=(first, first + timedelta(days=1)),
        features=pd.DataFrame({"value": [1, 2]}),
        targets=np.asarray(["rain", "clear"]),
    )
    baseline = HistoricalBaseline(
        kind=BaselineKind.ROLLING,
        target_group=TargetGroup.CONDITION,
    ).fit(dataset)

    assert baseline.predict((first + timedelta(days=2),))[0] == "clear"
