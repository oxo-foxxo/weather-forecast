from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from weather_platform.application.ports.weather_repository import (
    DailyActualsRepository,
    HourlyWeatherReader,
)
from weather_platform.domain.targets import aggregate_daily_actual
from weather_platform.domain.weather import WEATHER_CONTRACT_VERSION, DailyActual, WeatherInterval


@dataclass(frozen=True, slots=True)
class DailyTargetsReport:
    start_date: date
    end_date: date
    days_processed: int
    rows_persisted: int


class BuildDailyTargetsService:
    def __init__(
        self,
        *,
        hourly_reader: HourlyWeatherReader,
        daily_repository: DailyActualsRepository,
    ) -> None:
        self._hourly_reader = hourly_reader
        self._daily_repository = daily_repository

    def run(
        self,
        *,
        location_id: str,
        timezone: str,
        provider: str,
        interval: WeatherInterval,
    ) -> DailyTargetsReport:
        zone = ZoneInfo(timezone)
        rows: list[DailyActual] = []
        current = interval.start_date
        while current <= interval.end_date:
            local_start = datetime.combine(current, time.min, tzinfo=zone)
            local_end = datetime.combine(current + timedelta(days=1), time.min, tzinfo=zone)
            hourly = self._hourly_reader.load_hourly(
                location_id=location_id,
                provider=provider,
                contract_version=WEATHER_CONTRACT_VERSION,
                start=local_start.astimezone(UTC),
                end_exclusive=local_end.astimezone(UTC),
            )
            rows.append(
                aggregate_daily_actual(
                    hourly,
                    valid_date=current,
                    timezone=timezone,
                )
            )
            current += timedelta(days=1)
        persisted = self._daily_repository.upsert_daily(tuple(rows))
        return DailyTargetsReport(
            start_date=interval.start_date,
            end_date=interval.end_date,
            days_processed=len(rows),
            rows_persisted=persisted,
        )
