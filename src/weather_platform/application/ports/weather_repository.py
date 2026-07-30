from __future__ import annotations

from datetime import date, datetime
from typing import Protocol

from weather_platform.domain.data_quality import QualityResult
from weather_platform.domain.weather import DailyActual, HourlyWeather


class WeatherActualsRepository(Protocol):
    def has_complete_interval(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
        expected_hours: int,
    ) -> bool: ...

    def upsert_hourly(
        self,
        rows: tuple[HourlyWeather, ...],
        *,
        raw_payload_uri: str,
        contract_version: str,
    ) -> int: ...


class WeatherActualsReader(Protocol):
    def interval_count(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
    ) -> int: ...


class HourlyWeatherReader(Protocol):
    def load_hourly(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
    ) -> tuple[HourlyWeather, ...]: ...


class DailyActualsRepository(Protocol):
    def upsert_daily(self, rows: tuple[DailyActual, ...]) -> int: ...

    def load_daily(
        self,
        *,
        location_id: str,
        provider: str,
        start_date: date,
        end_date: date,
    ) -> tuple[DailyActual, ...]: ...


class DataQualityRepository(Protocol):
    def save(self, results: tuple[QualityResult, ...]) -> None: ...
