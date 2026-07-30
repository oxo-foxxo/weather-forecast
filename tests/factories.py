from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timedelta

from weather_platform.domain.weather import HourlyWeather


def hourly_weather_series(
    start: datetime,
    count: int,
    *,
    location_id: str = "moscow",
    provider: str = "open_meteo",
    weather_code: Callable[[int], int] | None = None,
) -> tuple[HourlyWeather, ...]:
    code_factory = weather_code or (lambda _: 1)
    return tuple(
        HourlyWeather(
            location_id=location_id,
            observed_at=start + timedelta(hours=index),
            provider=provider,
            temperature_2m=float(index),
            apparent_temperature=float(index - 1),
            relative_humidity_2m=float(40 + index % 50),
            dew_point_2m=float(index - 5),
            precipitation=1.0 if index % 10 == 0 else 0.0,
            rain=1.0 if index % 10 == 0 else 0.0,
            snowfall=2.0 if index % 24 == 0 else 0.0,
            cloud_cover=float(index % 101),
            pressure_msl=1000.0 + index % 10,
            surface_pressure=980.0 + index % 10,
            wind_speed_10m=3.0 + index % 5,
            wind_direction_10m=float((index * 15) % 360),
            wind_gusts_10m=5.0 + index % 8,
            visibility=10_000.0,
            weather_code=code_factory(index),
            shortwave_radiation=100.0 if 6 <= index % 24 <= 18 else 0.0,
            is_day=6 <= index % 24 <= 18,
            source_version="best_match",
        )
        for index in range(count)
    )
