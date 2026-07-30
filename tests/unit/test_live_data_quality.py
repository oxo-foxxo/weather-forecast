from datetime import UTC, date, datetime

from tests.factories import hourly_weather_series

from weather_platform.application.data_quality import (
    evaluate_hourly_batch,
    evaluate_live_hourly_batch,
)
from weather_platform.domain.data_quality import QualityStatus
from weather_platform.domain.weather import WeatherInterval


def test_live_coverage_only_requires_hours_available_at_cutoff() -> None:
    interval = WeatherInterval(date(2026, 1, 1), date(2026, 1, 2))
    rows = hourly_weather_series(datetime(2026, 1, 1, tzinfo=UTC), 26)

    historical_coverage = evaluate_hourly_batch(rows, interval)[0]
    live_coverage = evaluate_live_hourly_batch(
        rows,
        interval,
        cutoff_time=datetime(2026, 1, 2, 1, 30, tzinfo=UTC),
    )[0]

    assert historical_coverage.status is QualityStatus.FAILED
    assert historical_coverage.threshold == 48
    assert live_coverage.status is QualityStatus.PASSED
    assert live_coverage.threshold == 26
    assert dict(live_coverage.details)["scope"] == "available_at_cutoff"


def test_live_coverage_detects_missing_hour_before_cutoff() -> None:
    interval = WeatherInterval(date(2026, 1, 1), date(2026, 1, 2))
    complete_rows = hourly_weather_series(datetime(2026, 1, 1, tzinfo=UTC), 26)
    rows_with_gap = complete_rows[:10] + complete_rows[11:]

    coverage = evaluate_live_hourly_batch(
        rows_with_gap,
        interval,
        cutoff_time=datetime(2026, 1, 2, 1, 30, tzinfo=UTC),
    )[0]

    assert coverage.status is QualityStatus.FAILED
    assert coverage.observed_value == 25
    assert coverage.threshold == 26


def test_live_coverage_requires_aware_cutoff() -> None:
    interval = WeatherInterval(date(2026, 1, 1), date(2026, 1, 1))
    rows = hourly_weather_series(datetime(2026, 1, 1, tzinfo=UTC), 1)

    try:
        evaluate_live_hourly_batch(
            rows,
            interval,
            cutoff_time=datetime(2026, 1, 1),
        )
    except ValueError as exc:
        assert str(exc) == "Live quality cutoff must be timezone-aware"
    else:
        raise AssertionError("Naive cutoff must be rejected")
