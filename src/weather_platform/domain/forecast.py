from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from uuid import UUID, uuid5

from weather_platform.domain.weather import Location, WeatherClass

FORECAST_RUN_NAMESPACE = UUID("97865c0d-898f-4cfb-8d47-e95de9b8aed7")


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    name: str
    version: str
    run_id: str


@dataclass(frozen=True, slots=True)
class TemperatureForecast:
    minimum: float
    mean: float
    maximum: float

    def __post_init__(self) -> None:
        if not self.minimum <= self.mean <= self.maximum:
            raise ValueError("Forecast temperature targets are inconsistent")


@dataclass(frozen=True, slots=True)
class ConditionForecast:
    label: WeatherClass
    confidence: float
    probabilities: tuple[tuple[WeatherClass, float], ...]

    def __post_init__(self) -> None:
        values = dict(self.probabilities)
        if set(values) != set(WeatherClass):
            raise ValueError("Condition probabilities must cover every weather class")
        if any(value < 0 or value > 1 for value in values.values()):
            raise ValueError("Condition probabilities must be between zero and one")
        if abs(sum(values.values()) - 1.0) > 1e-6:
            raise ValueError("Condition probabilities must sum to one")
        if abs(values[self.label] - self.confidence) > 1e-9:
            raise ValueError("Condition confidence must match the predicted class")


@dataclass(frozen=True, slots=True)
class Forecast:
    run_id: UUID
    location: Location
    issue_time: datetime
    cutoff_time: datetime
    valid_date: date
    temperature: TemperatureForecast
    wind_gust_max_mps: float
    condition: ConditionForecast
    models: tuple[tuple[str, ModelIdentity], ...]
    feature_contract_version: str
    feature_dataset_hash: str

    def __post_init__(self) -> None:
        if self.issue_time.tzinfo is None or self.issue_time.utcoffset() is None:
            raise ValueError("Forecast issue time must be timezone-aware")
        if self.cutoff_time.tzinfo is None or self.cutoff_time.utcoffset() is None:
            raise ValueError("Forecast cutoff time must be timezone-aware")
        if self.valid_date <= self.issue_time.date():
            raise ValueError("Forecast valid date must follow issue date")
        if self.wind_gust_max_mps < 0:
            raise ValueError("Forecast wind gust cannot be negative")
        if {name for name, _ in self.models} != {"temperature", "wind-gust", "condition"}:
            raise ValueError("Forecast must contain all three model identities")


def deterministic_forecast_run_id(
    *,
    location_id: str,
    cutoff_time: datetime,
    valid_date: date,
    idempotency_key: str | None = None,
) -> UUID:
    logical_key = (
        f"{location_id}|{cutoff_time.isoformat()}|{valid_date.isoformat()}|"
        f"{idempotency_key or 'scheduled'}"
    )
    return uuid5(FORECAST_RUN_NAMESPACE, logical_key)
