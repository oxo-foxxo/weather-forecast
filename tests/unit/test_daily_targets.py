from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest
from tests.factories import hourly_weather_series

from weather_platform.domain.targets import (
    DailyTargetAggregationError,
    aggregate_daily_actual,
    dominant_daily_class,
    weather_class_for_code,
)
from weather_platform.domain.weather import WMO_WEATHER_CLASS, WeatherClass


@pytest.mark.parametrize(("code", "expected"), tuple(WMO_WEATHER_CLASS.items()))
def test_maps_every_supported_wmo_code(code: int, expected: WeatherClass) -> None:
    assert weather_class_for_code(code) is expected


def test_unknown_wmo_code_fails() -> None:
    with pytest.raises(DailyTargetAggregationError, match="Unsupported"):
        weather_class_for_code(777)


def test_daily_class_tie_uses_severity_priority() -> None:
    codes = (0,) * 12 + (95,) * 12
    assert dominant_daily_class(codes) is WeatherClass.THUNDERSTORM


def test_aggregates_complete_moscow_calendar_day() -> None:
    local_start = datetime(2026, 1, 15, tzinfo=ZoneInfo("Europe/Moscow"))
    rows = hourly_weather_series(
        local_start.astimezone(UTC),
        24,
        weather_code=lambda index: 61 if index < 13 else 1,
    )
    actual = aggregate_daily_actual(
        rows,
        valid_date=date(2026, 1, 15),
        timezone="Europe/Moscow",
    )
    assert actual.temperature_min == 0
    assert actual.temperature_mean == 11.5
    assert actual.temperature_max == 23
    assert actual.wind_gust_max == 12
    assert actual.weather_class is WeatherClass.RAIN


def test_rejects_incomplete_calendar_day() -> None:
    rows = hourly_weather_series(datetime(2026, 1, 1, tzinfo=UTC), 23)
    with pytest.raises(DailyTargetAggregationError, match="Expected 24"):
        aggregate_daily_actual(
            rows,
            valid_date=date(2026, 1, 1),
            timezone="UTC",
        )
