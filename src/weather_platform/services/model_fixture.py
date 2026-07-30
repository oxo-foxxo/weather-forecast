from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from weather_platform.config.settings import AppSettings
from weather_platform.domain.weather import HourlyWeather, Location
from weather_platform.features.builder import PointInTimeFeatureBuilder
from weather_platform.features.contract import FeatureContract, FeatureVector


def deterministic_feature_vector(settings: AppSettings) -> FeatureVector:
    location = Location(
        id=settings.location.id,
        name=settings.location.name,
        latitude=settings.location.latitude,
        longitude=settings.location.longitude,
        timezone=settings.location.timezone,
    )
    cutoff = datetime(2026, 1, 15, 15, 30, tzinfo=UTC)
    count = settings.features.minimum_history_hours
    first = cutoff.replace(minute=0) - timedelta(hours=count - 1)
    rows = tuple(
        HourlyWeather(
            location_id=location.id,
            observed_at=first + timedelta(hours=index),
            provider="fixture",
            temperature_2m=-5.0 + index % 24 * 0.4,
            apparent_temperature=-7.0 + index % 24 * 0.4,
            relative_humidity_2m=70.0,
            dew_point_2m=-8.0,
            precipitation=0.2 if index % 19 == 0 else 0.0,
            rain=0.0,
            snowfall=0.2 if index % 19 == 0 else 0.0,
            cloud_cover=60.0,
            pressure_msl=1012.0,
            surface_pressure=990.0,
            wind_speed_10m=4.0,
            wind_direction_10m=float(index % 360),
            wind_gusts_10m=8.0,
            visibility=10000.0,
            weather_code=71 if index % 19 == 0 else 3,
            shortwave_radiation=100.0 if 7 <= index % 24 <= 16 else 0.0,
            is_day=7 <= index % 24 <= 16,
            source_version="fixture-v1",
        )
        for index in range(count)
    )
    return PointInTimeFeatureBuilder(FeatureContract.from_settings(settings.features)).build(
        rows,
        cutoff_time=cutoff,
        valid_date=cutoff.date() + timedelta(days=1),
        location=location,
    )


def deterministic_model_input(settings: AppSettings) -> pd.DataFrame:
    return pd.DataFrame([deterministic_feature_vector(settings).as_dict()])
