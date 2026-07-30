from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from tests.factories import hourly_weather_series

from weather_platform.domain.weather import DailyActual, Location, WeatherClass
from weather_platform.features.builder import PointInTimeFeatureBuilder
from weather_platform.features.contract import (
    FeatureContract,
    FeatureContractViolation,
    feature_vector_fingerprint,
)
from weather_platform.features.training import build_training_examples


def _contract() -> FeatureContract:
    return FeatureContract(
        version="1",
        lags_hours=(1, 3, 6, 24),
        rolling_windows_hours=(6, 12, 24),
        categorical_windows_hours=(24,),
        minimum_history_hours=25,
    )


def _location() -> Location:
    return Location("moscow", "Moscow", 55.7558, 37.6173, "Europe/Moscow")


def test_builds_lag_rolling_calendar_and_categorical_features() -> None:
    anchor = datetime(2026, 1, 10, 15, tzinfo=UTC)
    rows = hourly_weather_series(anchor - timedelta(hours=24), 25)
    vector = PointInTimeFeatureBuilder(_contract()).build(
        rows,
        cutoff_time=anchor + timedelta(minutes=30),
        valid_date=date(2026, 1, 11),
        location=_location(),
    )
    features = vector.as_dict()
    assert features["temperature_2m_latest"] == 24
    assert features["temperature_2m_lag_1h"] == 23
    assert features["temperature_2m_lag_24h"] == 0
    assert features["temperature_2m_rolling_6h_mean"] == 21.5
    assert features["previous_weather_class"] == "cloudy"
    assert features["weather_class_cloudy_proportion_24h"] == 1
    assert 6 < float(features["daylight_duration_hours"]) < 9
    assert vector.feature_timestamp <= vector.cutoff_time


def test_future_rows_do_not_change_historical_feature_vector() -> None:
    anchor = datetime(2026, 1, 10, 15, tzinfo=UTC)
    rows = hourly_weather_series(anchor - timedelta(hours=24), 25)
    builder = PointInTimeFeatureBuilder(_contract())
    original = builder.build(
        rows,
        cutoff_time=anchor + timedelta(minutes=30),
        valid_date=date(2026, 1, 11),
        location=_location(),
    )
    future = replace(
        rows[-1],
        observed_at=anchor + timedelta(hours=1),
        temperature_2m=999.0,
        wind_gusts_10m=999.0,
    )
    with_future = builder.build(
        (*rows, future),
        cutoff_time=anchor + timedelta(minutes=30),
        valid_date=date(2026, 1, 11),
        location=_location(),
    )
    assert with_future == original


def test_missing_hour_fails_feature_contract() -> None:
    anchor = datetime(2026, 1, 10, 15, tzinfo=UTC)
    rows = hourly_weather_series(anchor - timedelta(hours=25), 26)
    rows_with_gap = rows[:10] + rows[11:]
    with pytest.raises(FeatureContractViolation, match="history hours"):
        PointInTimeFeatureBuilder(_contract()).build(
            rows_with_gap,
            cutoff_time=anchor + timedelta(minutes=30),
            valid_date=date(2026, 1, 11),
            location=_location(),
        )


def test_feature_fingerprint_is_deterministic() -> None:
    anchor = datetime(2026, 1, 10, 15, tzinfo=UTC)
    rows = hourly_weather_series(anchor - timedelta(hours=24), 25)
    vector = PointInTimeFeatureBuilder(_contract()).build(
        rows,
        cutoff_time=anchor + timedelta(minutes=30),
        valid_date=date(2026, 1, 11),
        location=_location(),
    )
    assert feature_vector_fingerprint(vector) == feature_vector_fingerprint(vector)
    changed = replace(vector, valid_date=date(2026, 1, 12))
    assert feature_vector_fingerprint(vector) != feature_vector_fingerprint(changed)


def test_training_example_keeps_targets_outside_feature_columns() -> None:
    issue_date = date(2026, 1, 10)
    cutoff = datetime(2026, 1, 10, 18, 30, tzinfo=ZoneInfo("Europe/Moscow"))
    anchor = cutoff.astimezone(UTC).replace(minute=0)
    rows = hourly_weather_series(anchor - timedelta(hours=24), 25)
    target = DailyActual(
        location_id="moscow",
        valid_date=date(2026, 1, 11),
        temperature_min=-5,
        temperature_mean=0,
        temperature_max=3,
        wind_gust_max=12,
        weather_class=WeatherClass.SNOW,
        provider="open_meteo",
        source_version="best_match",
    )
    examples = build_training_examples(
        PointInTimeFeatureBuilder(_contract()),
        hourly_rows=rows,
        daily_actuals=(target,),
        location=_location(),
        first_issue_date=issue_date,
        last_issue_date=issue_date,
        issue_hour=18,
        issue_minute=30,
    )
    assert examples[0].targets is target
    assert "temperature_min" not in examples[0].features.as_dict()
    assert "weather_class" not in examples[0].features.as_dict()
