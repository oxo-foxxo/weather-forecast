from __future__ import annotations

from collections import Counter
from datetime import date, timedelta
from itertools import pairwise
from statistics import fmean
from zoneinfo import ZoneInfo

from weather_platform.domain.weather import (
    WMO_WEATHER_CLASS,
    DailyActual,
    HourlyWeather,
    WeatherClass,
)

WEATHER_SEVERITY: dict[WeatherClass, int] = {
    WeatherClass.CLEAR: 0,
    WeatherClass.CLOUDY: 1,
    WeatherClass.FOG: 2,
    WeatherClass.RAIN: 3,
    WeatherClass.SNOW: 4,
    WeatherClass.THUNDERSTORM: 5,
}


class DailyTargetAggregationError(ValueError):
    pass


def weather_class_for_code(code: int) -> WeatherClass:
    try:
        return WMO_WEATHER_CLASS[code]
    except KeyError as exc:
        raise DailyTargetAggregationError(f"Unsupported WMO weather code: {code}") from exc


def dominant_daily_class(codes: tuple[int, ...]) -> WeatherClass:
    if not codes:
        raise DailyTargetAggregationError("Cannot determine a daily class without hourly codes")
    counts = Counter(weather_class_for_code(code) for code in codes)
    return max(
        counts, key=lambda weather_class: (counts[weather_class], WEATHER_SEVERITY[weather_class])
    )


def aggregate_daily_actual(
    rows: tuple[HourlyWeather, ...],
    *,
    valid_date: date,
    timezone: str,
) -> DailyActual:
    zone = ZoneInfo(timezone)
    selected = tuple(
        sorted(
            (row for row in rows if row.observed_at.astimezone(zone).date() == valid_date),
            key=lambda row: row.observed_at,
        )
    )
    if len(selected) != 24:
        raise DailyTargetAggregationError(
            f"Expected 24 hourly rows for {valid_date}, observed {len(selected)}"
        )
    timestamps = {row.observed_at for row in selected}
    if len(timestamps) != len(selected):
        raise DailyTargetAggregationError("Daily hourly timestamps must be unique")
    if any(
        current.observed_at - previous.observed_at != timedelta(hours=1)
        for previous, current in pairwise(selected)
    ):
        raise DailyTargetAggregationError("Daily hourly timestamps must be contiguous")
    providers = {row.provider for row in selected}
    source_versions = {row.source_version for row in selected}
    location_ids = {row.location_id for row in selected}
    if len(providers) != 1 or len(source_versions) != 1 or len(location_ids) != 1:
        raise DailyTargetAggregationError(
            "Daily target source, version and location must be consistent"
        )
    temperatures = tuple(row.temperature_2m for row in selected)
    return DailyActual(
        location_id=selected[0].location_id,
        valid_date=valid_date,
        temperature_min=min(temperatures),
        temperature_mean=fmean(temperatures),
        temperature_max=max(temperatures),
        wind_gust_max=max(row.wind_gusts_10m for row in selected),
        weather_class=dominant_daily_class(tuple(row.weather_code for row in selected)),
        provider=selected[0].provider,
        source_version=selected[0].source_version,
    )
