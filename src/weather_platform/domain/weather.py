from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum


class WeatherVariable(StrEnum):
    TEMPERATURE_2M = "temperature_2m"
    APPARENT_TEMPERATURE = "apparent_temperature"
    RELATIVE_HUMIDITY_2M = "relative_humidity_2m"
    DEW_POINT_2M = "dew_point_2m"
    PRECIPITATION = "precipitation"
    RAIN = "rain"
    SNOWFALL = "snowfall"
    CLOUD_COVER = "cloud_cover"
    PRESSURE_MSL = "pressure_msl"
    SURFACE_PRESSURE = "surface_pressure"
    WIND_SPEED_10M = "wind_speed_10m"
    WIND_DIRECTION_10M = "wind_direction_10m"
    WIND_GUSTS_10M = "wind_gusts_10m"
    VISIBILITY = "visibility"
    WEATHER_CODE = "weather_code"
    SHORTWAVE_RADIATION = "shortwave_radiation"
    IS_DAY = "is_day"


WEATHER_VARIABLES: tuple[WeatherVariable, ...] = tuple(WeatherVariable)
WEATHER_CONTRACT_VERSION = "1"


class WeatherClass(StrEnum):
    CLEAR = "clear"
    CLOUDY = "cloudy"
    FOG = "fog"
    RAIN = "rain"
    SNOW = "snow"
    THUNDERSTORM = "thunderstorm"


WMO_WEATHER_CLASS: dict[int, WeatherClass] = {
    0: WeatherClass.CLEAR,
    1: WeatherClass.CLOUDY,
    2: WeatherClass.CLOUDY,
    3: WeatherClass.CLOUDY,
    45: WeatherClass.FOG,
    48: WeatherClass.FOG,
    51: WeatherClass.RAIN,
    53: WeatherClass.RAIN,
    55: WeatherClass.RAIN,
    56: WeatherClass.RAIN,
    57: WeatherClass.RAIN,
    61: WeatherClass.RAIN,
    63: WeatherClass.RAIN,
    65: WeatherClass.RAIN,
    66: WeatherClass.RAIN,
    67: WeatherClass.RAIN,
    80: WeatherClass.RAIN,
    81: WeatherClass.RAIN,
    82: WeatherClass.RAIN,
    71: WeatherClass.SNOW,
    73: WeatherClass.SNOW,
    75: WeatherClass.SNOW,
    77: WeatherClass.SNOW,
    85: WeatherClass.SNOW,
    86: WeatherClass.SNOW,
    95: WeatherClass.THUNDERSTORM,
    96: WeatherClass.THUNDERSTORM,
    99: WeatherClass.THUNDERSTORM,
}


@dataclass(frozen=True, slots=True)
class Location:
    id: str
    name: str
    latitude: float
    longitude: float
    timezone: str


@dataclass(frozen=True, slots=True)
class HourlyWeather:
    location_id: str
    observed_at: datetime
    provider: str
    temperature_2m: float
    apparent_temperature: float
    relative_humidity_2m: float
    dew_point_2m: float
    precipitation: float
    rain: float
    snowfall: float
    cloud_cover: float
    pressure_msl: float
    surface_pressure: float
    wind_speed_10m: float
    wind_direction_10m: float
    wind_gusts_10m: float
    visibility: float | None
    weather_code: int
    shortwave_radiation: float
    is_day: bool
    source_version: str

    def __post_init__(self) -> None:
        if self.observed_at.tzinfo is None or self.observed_at.utcoffset() is None:
            raise ValueError("Weather observation timestamp must be timezone-aware")


@dataclass(frozen=True, slots=True)
class WeatherInterval:
    start_date: date
    end_date: date

    def __post_init__(self) -> None:
        if self.end_date < self.start_date:
            raise ValueError("Weather interval end date cannot precede start date")

    @property
    def expected_hours(self) -> int:
        return ((self.end_date - self.start_date).days + 1) * 24


@dataclass(frozen=True, slots=True)
class DailyActual:
    location_id: str
    valid_date: date
    temperature_min: float
    temperature_mean: float
    temperature_max: float
    wind_gust_max: float
    weather_class: WeatherClass
    provider: str
    source_version: str

    def __post_init__(self) -> None:
        if not self.temperature_min <= self.temperature_mean <= self.temperature_max:
            raise ValueError("Daily temperature targets are inconsistent")
        if self.wind_gust_max < 0:
            raise ValueError("Daily wind gust target cannot be negative")
