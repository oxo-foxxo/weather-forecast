from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from uuid import UUID

from weather_platform.domain.forecast import ModelIdentity


@dataclass(frozen=True, slots=True)
class ForecastEvaluation:
    forecast_run_id: UUID
    model: ModelIdentity
    valid_date: date
    target: str
    actual: float | str
    prediction: float | str
    error_fields: tuple[tuple[str, float], ...]
    evaluated_at: datetime

    def __post_init__(self) -> None:
        if self.evaluated_at.tzinfo is None or self.evaluated_at.utcoffset() is None:
            raise ValueError("Evaluation timestamp must be timezone-aware")
