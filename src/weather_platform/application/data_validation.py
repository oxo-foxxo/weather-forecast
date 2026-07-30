from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta

from weather_platform.application.ports.weather_repository import WeatherActualsReader
from weather_platform.domain.weather import WEATHER_CONTRACT_VERSION, WeatherInterval


@dataclass(frozen=True, slots=True)
class DataValidationReport:
    observed_hours: int
    expected_hours: int
    complete: bool
    contract_version: str


def validate_persisted_interval(
    repository: WeatherActualsReader,
    *,
    location_id: str,
    provider: str,
    interval: WeatherInterval,
) -> DataValidationReport:
    start = datetime.combine(interval.start_date, time.min, tzinfo=UTC)
    end_exclusive = datetime.combine(
        interval.end_date + timedelta(days=1),
        time.min,
        tzinfo=UTC,
    )
    observed = repository.interval_count(
        location_id=location_id,
        provider=provider,
        contract_version=WEATHER_CONTRACT_VERSION,
        start=start,
        end_exclusive=end_exclusive,
    )
    return DataValidationReport(
        observed_hours=observed,
        expected_hours=interval.expected_hours,
        complete=observed == interval.expected_hours,
        contract_version=WEATHER_CONTRACT_VERSION,
    )
