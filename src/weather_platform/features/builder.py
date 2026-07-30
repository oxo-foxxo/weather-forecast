from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from datetime import date, datetime, timedelta
from itertools import pairwise
from statistics import fmean, median, pstdev
from zoneinfo import ZoneInfo

from weather_platform.domain.targets import weather_class_for_code
from weather_platform.domain.weather import HourlyWeather, Location, WeatherClass
from weather_platform.features.contract import (
    FeatureContract,
    FeatureContractViolation,
    FeatureValue,
    FeatureVector,
)

NumericAccessor = Callable[[HourlyWeather], float]
ROLLING_VARIABLES: dict[str, NumericAccessor] = {
    "temperature_2m": lambda row: row.temperature_2m,
    "apparent_temperature": lambda row: row.apparent_temperature,
    "relative_humidity_2m": lambda row: row.relative_humidity_2m,
    "dew_point_2m": lambda row: row.dew_point_2m,
    "precipitation": lambda row: row.precipitation,
    "rain": lambda row: row.rain,
    "snowfall": lambda row: row.snowfall,
    "cloud_cover": lambda row: row.cloud_cover,
    "pressure_msl": lambda row: row.pressure_msl,
    "surface_pressure": lambda row: row.surface_pressure,
    "wind_speed_10m": lambda row: row.wind_speed_10m,
    "wind_gusts_10m": lambda row: row.wind_gusts_10m,
    "shortwave_radiation": lambda row: row.shortwave_radiation,
}
LAG_VARIABLES: dict[str, NumericAccessor] = {
    **ROLLING_VARIABLES,
    "wind_direction_10m": lambda row: row.wind_direction_10m,
}
PRECIPITATION_VARIABLES = {
    "precipitation": ROLLING_VARIABLES["precipitation"],
    "snowfall": ROLLING_VARIABLES["snowfall"],
}


class PointInTimeFeatureBuilder:
    def __init__(self, contract: FeatureContract) -> None:
        self._contract = contract

    @property
    def minimum_history_hours(self) -> int:
        return self._contract.minimum_history_hours

    def build(
        self,
        rows: tuple[HourlyWeather, ...],
        *,
        cutoff_time: datetime,
        valid_date: date,
        location: Location,
    ) -> FeatureVector:
        if cutoff_time.tzinfo is None or cutoff_time.utcoffset() is None:
            raise FeatureContractViolation("Cutoff timestamp must be timezone-aware")
        if valid_date <= cutoff_time.astimezone(ZoneInfo(location.timezone)).date():
            raise FeatureContractViolation("Valid date must follow the local cutoff date")
        eligible = tuple(
            sorted(
                (
                    row
                    for row in rows
                    if row.location_id == location.id and row.observed_at <= cutoff_time
                ),
                key=lambda row: row.observed_at,
            )
        )
        if not eligible:
            raise FeatureContractViolation("No weather history is available at cutoff")
        if len({row.observed_at for row in eligible}) != len(eligible):
            raise FeatureContractViolation("Weather history contains duplicate timestamps")
        if len({row.provider for row in eligible}) != 1:
            raise FeatureContractViolation("Weather history contains multiple providers")
        if len({row.source_version for row in eligible}) != 1:
            raise FeatureContractViolation("Weather history contains multiple source versions")
        anchor = eligible[-1].observed_at
        if cutoff_time - anchor > timedelta(hours=2):
            raise FeatureContractViolation("Latest weather observation is stale at cutoff")
        by_timestamp = {row.observed_at: row for row in eligible}
        required_start = anchor - timedelta(hours=self._contract.minimum_history_hours - 1)
        history = tuple(row for row in eligible if row.observed_at >= required_start)
        if len(history) < self._contract.minimum_history_hours:
            raise FeatureContractViolation(
                f"Expected {self._contract.minimum_history_hours} history hours, "
                f"observed {len(history)}"
            )
        _validate_hourly_continuity(history)
        features: dict[str, FeatureValue] = {}
        self._add_calendar_features(features, valid_date, location)
        self._add_latest_and_lag_features(features, history[-1], anchor, by_timestamp)
        self._add_rolling_features(features, history, anchor)
        self._add_categorical_features(features, history)
        return FeatureVector(
            contract_version=self._contract.version,
            cutoff_time=cutoff_time,
            feature_timestamp=anchor,
            valid_date=valid_date,
            values=tuple(sorted(features.items())),
        )

    def _add_calendar_features(
        self,
        features: dict[str, FeatureValue],
        valid_date: date,
        location: Location,
    ) -> None:
        day_of_year = valid_date.timetuple().tm_yday
        angle = 2 * math.pi * day_of_year / 365.2425
        features.update(
            {
                "day_of_week": valid_date.weekday(),
                "month": valid_date.month,
                "day_of_year": day_of_year,
                "season": _season(valid_date.month),
                "day_of_year_sin": math.sin(angle),
                "day_of_year_cos": math.cos(angle),
                "daylight_duration_hours": _daylight_duration_hours(
                    location.latitude,
                    day_of_year,
                ),
            }
        )

    def _add_latest_and_lag_features(
        self,
        features: dict[str, FeatureValue],
        latest: HourlyWeather,
        anchor: datetime,
        by_timestamp: dict[datetime, HourlyWeather],
    ) -> None:
        for name, accessor in LAG_VARIABLES.items():
            features[f"{name}_latest"] = accessor(latest)
            for lag in self._contract.lags_hours:
                lagged = by_timestamp.get(anchor - timedelta(hours=lag))
                if lagged is None:
                    raise FeatureContractViolation(f"Missing exact {lag}-hour lag for {name}")
                features[f"{name}_lag_{lag}h"] = accessor(lagged)
        wind_radians = math.radians(latest.wind_direction_10m)
        features["wind_direction_sin"] = math.sin(wind_radians)
        features["wind_direction_cos"] = math.cos(wind_radians)

    def _add_rolling_features(
        self,
        features: dict[str, FeatureValue],
        history: tuple[HourlyWeather, ...],
        anchor: datetime,
    ) -> None:
        for window in self._contract.rolling_windows_hours:
            window_rows = _window_rows(history, anchor, window)
            for name, accessor in ROLLING_VARIABLES.items():
                values = tuple(accessor(row) for row in window_rows)
                mean = fmean(values)
                prefix = f"{name}_rolling_{window}h"
                features[f"{prefix}_mean"] = mean
                features[f"{prefix}_median"] = median(values)
                features[f"{prefix}_std"] = pstdev(values)
                features[f"{prefix}_min"] = min(values)
                features[f"{prefix}_max"] = max(values)
                features[f"{prefix}_slope"] = _slope(values)
                features[f"{prefix}_latest_minus_mean"] = values[-1] - mean
            for name, accessor in PRECIPITATION_VARIABLES.items():
                values = tuple(accessor(row) for row in window_rows)
                prefix = f"{name}_rolling_{window}h"
                features[f"{prefix}_sum"] = sum(values)
                features[f"{prefix}_nonzero_count"] = sum(value > 0 for value in values)
                features[f"{prefix}_hours_since_nonzero"] = _hours_since_nonzero(values)

    def _add_categorical_features(
        self,
        features: dict[str, FeatureValue],
        history: tuple[HourlyWeather, ...],
    ) -> None:
        latest_classes = tuple(weather_class_for_code(row.weather_code) for row in history)
        features["previous_weather_class"] = latest_classes[-1]
        features["current_weather_class_duration_hours"] = _current_class_duration(latest_classes)
        for window in self._contract.categorical_windows_hours:
            rows = history[-window:]
            classes = latest_classes[-window:]
            counts = Counter(classes)
            for weather_class in WeatherClass:
                features[f"weather_class_{weather_class.value}_proportion_{window}h"] = (
                    counts[weather_class] / window
                )
            features[f"weather_class_transitions_{window}h"] = sum(
                previous != current for previous, current in pairwise(classes)
            )
            for weather_class in (
                WeatherClass.RAIN,
                WeatherClass.SNOW,
                WeatherClass.FOG,
            ):
                features[f"weather_class_{weather_class.value}_hours_{window}h"] = counts[
                    weather_class
                ]
            daylight_hours = sum(row.is_day for row in rows)
            night_hours = window - daylight_hours
            features[f"is_day_ratio_{window}h"] = daylight_hours / window
            features[f"day_night_ratio_{window}h"] = (
                daylight_hours / night_hours if night_hours else float(daylight_hours)
            )


def _window_rows(
    history: tuple[HourlyWeather, ...],
    anchor: datetime,
    window: int,
) -> tuple[HourlyWeather, ...]:
    start_exclusive = anchor - timedelta(hours=window)
    rows = tuple(row for row in history if start_exclusive < row.observed_at <= anchor)
    if len(rows) != window:
        raise FeatureContractViolation(
            f"Expected {window} rows in rolling window, observed {len(rows)}"
        )
    return rows


def _validate_hourly_continuity(rows: tuple[HourlyWeather, ...]) -> None:
    if any(
        current.observed_at - previous.observed_at != timedelta(hours=1)
        for previous, current in pairwise(rows)
    ):
        raise FeatureContractViolation("Weather history must be contiguous and hourly")


def _slope(values: tuple[float, ...]) -> float:
    count = len(values)
    x_mean = (count - 1) / 2
    y_mean = fmean(values)
    denominator = sum((index - x_mean) ** 2 for index in range(count))
    if denominator == 0:
        return 0.0
    return (
        sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values)) / denominator
    )


def _hours_since_nonzero(values: tuple[float, ...]) -> float:
    for hours, value in enumerate(reversed(values)):
        if value > 0:
            return float(hours)
    return float(len(values))


def _current_class_duration(classes: tuple[WeatherClass, ...]) -> int:
    current = classes[-1]
    duration = 0
    for weather_class in reversed(classes):
        if weather_class != current:
            break
        duration += 1
    return duration


def _season(month: int) -> str:
    if month in {12, 1, 2}:
        return "winter"
    if month in {3, 4, 5}:
        return "spring"
    if month in {6, 7, 8}:
        return "summer"
    return "autumn"


def _daylight_duration_hours(latitude: float, day_of_year: int) -> float:
    latitude_radians = math.radians(latitude)
    declination = math.radians(23.44 * math.sin(2 * math.pi * (284 + day_of_year) / 365.2425))
    cosine_hour_angle = -math.tan(latitude_radians) * math.tan(declination)
    hour_angle = math.acos(max(-1.0, min(1.0, cosine_hour_angle)))
    return 24 * hour_angle / math.pi
