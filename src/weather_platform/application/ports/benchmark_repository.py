from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Protocol

from weather_platform.application.ports.weather_sources import AnalystForecast


@dataclass(frozen=True, slots=True)
class IssuedBenchmarkForecast:
    location_id: str
    provider: str
    provider_model: str
    issue_time: datetime
    valid_date: date
    lead_time_hours: int
    target: str
    prediction: float | str
    probabilities: tuple[tuple[str, float], ...] | None


class BenchmarkRepository(Protocol):
    def save_analyst_forecasts(
        self,
        forecasts: tuple[AnalystForecast, ...],
        *,
        raw_payload_uri: str,
    ) -> int: ...

    def save_external_forecasts(
        self,
        forecasts: tuple[IssuedBenchmarkForecast, ...],
        *,
        raw_payload_uri: str,
    ) -> int: ...
