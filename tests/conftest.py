from __future__ import annotations

from datetime import date

import pytest


@pytest.fixture
def open_meteo_payload() -> dict[str, object]:
    start = date(2026, 1, 1)
    timestamps = [f"{start.isoformat()}T{hour:02d}:00" for hour in range(24)]
    timestamp_values: list[object] = [*timestamps]
    units = {
        "time": "iso8601",
        "temperature_2m": "°C",
        "apparent_temperature": "°C",
        "relative_humidity_2m": "%",
        "dew_point_2m": "°C",
        "precipitation": "mm",
        "rain": "mm",
        "snowfall": "cm",
        "cloud_cover": "%",
        "pressure_msl": "hPa",
        "surface_pressure": "hPa",
        "wind_speed_10m": "m/s",
        "wind_direction_10m": "°",
        "wind_gusts_10m": "m/s",
        "visibility": "m",
        "weather_code": "wmo code",
        "shortwave_radiation": "W/m²",
        "is_day": "",
    }
    values: dict[str, list[object]] = {
        "time": timestamp_values,
        "temperature_2m": [10.0] * 24,
        "apparent_temperature": [9.0] * 24,
        "relative_humidity_2m": [70.0] * 24,
        "dew_point_2m": [5.0] * 24,
        "precipitation": [0.0] * 24,
        "rain": [0.0] * 24,
        "snowfall": [0.0] * 24,
        "cloud_cover": [50.0] * 24,
        "pressure_msl": [1010.0] * 24,
        "surface_pressure": [990.0] * 24,
        "wind_speed_10m": [5.0] * 24,
        "wind_direction_10m": [180.0] * 24,
        "wind_gusts_10m": [8.0] * 24,
        "visibility": [10_000.0] * 24,
        "weather_code": [1] * 24,
        "shortwave_radiation": [100.0] * 24,
        "is_day": [1] * 24,
    }
    return {
        "latitude": 55.75,
        "longitude": 37.625,
        "generationtime_ms": 1.2,
        "utc_offset_seconds": 0,
        "timezone": "GMT",
        "timezone_abbreviation": "GMT",
        "elevation": 156.0,
        "hourly_units": units,
        "hourly": values,
    }
