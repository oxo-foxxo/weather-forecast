from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Protocol

from weather_platform.domain.weather import HourlyWeather, Location, WeatherInterval


@dataclass(frozen=True, slots=True)
class HistoricalWeatherRequest:
    location: Location
    start_date: date
    end_date: date
    model: str


@dataclass(frozen=True, slots=True)
class LiveWeatherRequest:
    location: Location
    start_date: date
    end_date: date


@dataclass(frozen=True, slots=True)
class ExternalForecastRequest:
    location: Location
    issue_time: datetime
    valid_date: date
    provider_model: str | None = None


@dataclass(frozen=True, slots=True)
class RawWeatherResponse:
    provider: str
    dataset: str
    source_version: str
    fetched_at: datetime
    request_url: str
    request_parameters: tuple[tuple[str, str], ...]
    payload: bytes


@dataclass(frozen=True, slots=True)
class NormalizedWeatherBatch:
    rows: tuple[HourlyWeather, ...]
    provider_units: tuple[tuple[str, str], ...]
    conversion_metadata: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class AnalystForecast:
    location_id: str
    issue_time: datetime
    valid_date: date
    target: str
    predicted_value: float | str
    probabilities: tuple[tuple[str, float], ...] | None
    source_id: str
    model_version: str | None


class HistoricalWeatherSource(Protocol):
    def fetch(self, request: HistoricalWeatherRequest) -> RawWeatherResponse: ...


class LiveWeatherSource(Protocol):
    def fetch(self, request: LiveWeatherRequest) -> RawWeatherResponse: ...


class ExternalForecastSource(Protocol):
    def fetch(self, request: ExternalForecastRequest) -> RawWeatherResponse: ...


class AnalystForecastSource(Protocol):
    def read(self, path: Path) -> tuple[AnalystForecast, ...]: ...


class WeatherResponseNormalizer(Protocol):
    def normalize(
        self,
        raw: RawWeatherResponse,
        *,
        location_id: str,
        interval: WeatherInterval,
    ) -> NormalizedWeatherBatch: ...
