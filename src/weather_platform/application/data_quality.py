from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, time
from itertools import pairwise

from weather_platform.domain.data_quality import (
    QualityResult,
    QualitySeverity,
    QualityStatus,
)
from weather_platform.domain.weather import HourlyWeather, WeatherInterval


def evaluate_hourly_batch(
    rows: tuple[HourlyWeather, ...],
    interval: WeatherInterval,
) -> tuple[QualityResult, ...]:
    interval_start = rows[0].observed_at if rows else None
    interval_end = rows[-1].observed_at if rows else None
    expected = interval.expected_hours
    unique_timestamps = len({row.observed_at for row in rows})
    results = [
        QualityResult(
            dataset="hourly_weather",
            check="expected_interval_coverage",
            severity=QualitySeverity.CRITICAL,
            status=QualityStatus.PASSED if len(rows) == expected else QualityStatus.FAILED,
            observed_value=float(len(rows)),
            threshold=float(expected),
            interval_start=interval_start,
            interval_end=interval_end,
        ),
        QualityResult(
            dataset="hourly_weather",
            check="unique_timestamps",
            severity=QualitySeverity.CRITICAL,
            status=QualityStatus.PASSED if unique_timestamps == len(rows) else QualityStatus.FAILED,
            observed_value=float(unique_timestamps),
            threshold=float(len(rows)),
            interval_start=interval_start,
            interval_end=interval_end,
        ),
    ]
    maximum_temperature_jump = max(
        (
            abs(current.temperature_2m - previous.temperature_2m)
            for previous, current in pairwise(rows)
        ),
        default=0.0,
    )
    results.append(
        QualityResult(
            dataset="hourly_weather",
            check="hourly_temperature_jump",
            severity=QualitySeverity.WARNING,
            status=QualityStatus.PASSED if maximum_temperature_jump <= 15 else QualityStatus.FAILED,
            observed_value=maximum_temperature_jump,
            threshold=15.0,
            interval_start=interval_start,
            interval_end=interval_end,
        )
    )
    missing_visibility = sum(row.visibility is None for row in rows)
    results.append(
        QualityResult(
            dataset="hourly_weather",
            check="visibility_availability",
            severity=QualitySeverity.WARNING,
            status=(QualityStatus.PASSED if missing_visibility == 0 else QualityStatus.FAILED),
            observed_value=float(missing_visibility),
            threshold=0.0,
            interval_start=interval_start,
            interval_end=interval_end,
            details=(("policy", "excluded_from_features_when_provider_unavailable"),),
        )
    )
    return tuple(results)


def evaluate_live_hourly_batch(
    rows: tuple[HourlyWeather, ...],
    interval: WeatherInterval,
    *,
    cutoff_time: datetime,
) -> tuple[QualityResult, ...]:
    if cutoff_time.tzinfo is None or cutoff_time.utcoffset() is None:
        raise ValueError("Live quality cutoff must be timezone-aware")
    results = evaluate_hourly_batch(rows, interval)
    interval_start = datetime.combine(interval.start_date, time.min, tzinfo=UTC)
    interval_end = datetime.combine(interval.end_date, time(hour=23), tzinfo=UTC)
    cutoff_hour = cutoff_time.astimezone(UTC).replace(minute=0, second=0, microsecond=0)
    expected_end = min(cutoff_hour, interval_end)
    expected_hours = max(
        0,
        int((expected_end - interval_start).total_seconds() // 3600) + 1,
    )
    coverage = results[0]
    live_coverage = replace(
        coverage,
        status=(QualityStatus.PASSED if len(rows) == expected_hours else QualityStatus.FAILED),
        threshold=float(expected_hours),
        details=(("scope", "available_at_cutoff"),),
    )
    return (live_coverage, *results[1:])
