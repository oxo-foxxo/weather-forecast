from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from weather_platform.domain.weather import DailyActual, WeatherClass
from weather_platform.features.contract import FeatureVector, TrainingExample
from weather_platform.modeling.dataset import build_supervised_dataset
from weather_platform.modeling.types import TargetGroup


def _example(valid_date: date, value: float) -> TrainingExample:
    cutoff = datetime.combine(valid_date - timedelta(days=1), datetime.min.time(), tzinfo=UTC)
    return TrainingExample(
        features=FeatureVector(
            contract_version="1",
            cutoff_time=cutoff,
            feature_timestamp=cutoff,
            valid_date=valid_date,
            values=(("feature", value),),
        ),
        targets=DailyActual(
            location_id="moscow",
            valid_date=valid_date,
            temperature_min=value - 1,
            temperature_mean=value,
            temperature_max=value + 1,
            wind_gust_max=value + 2,
            weather_class=WeatherClass.CLEAR,
            provider="fixture",
            source_version="1",
        ),
    )


def test_dataset_builder_orders_dates_and_maps_every_target_group() -> None:
    first = date(2026, 1, 1)
    examples = (_example(first + timedelta(days=1), 2), _example(first, 1))

    temperature = build_supervised_dataset(examples, target_group=TargetGroup.TEMPERATURE)
    wind = build_supervised_dataset(examples, target_group=TargetGroup.WIND_GUST)
    condition = build_supervised_dataset(examples, target_group=TargetGroup.CONDITION)

    assert temperature.dates == (first, first + timedelta(days=1))
    assert temperature.targets.shape == (2, 3)
    assert wind.targets.tolist() == [3.0, 4.0]
    assert condition.targets.tolist() == ["clear", "clear"]


def test_dataset_builder_rejects_empty_and_duplicate_dates() -> None:
    valid_date = date(2026, 1, 1)
    with pytest.raises(ValueError, match="empty"):
        build_supervised_dataset((), target_group=TargetGroup.WIND_GUST)
    with pytest.raises(ValueError, match="unique"):
        build_supervised_dataset(
            (_example(valid_date, 1), _example(valid_date, 2)),
            target_group=TargetGroup.WIND_GUST,
        )
