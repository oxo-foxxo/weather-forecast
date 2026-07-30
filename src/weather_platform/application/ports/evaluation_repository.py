from __future__ import annotations

from datetime import date
from typing import Protocol

from weather_platform.domain.evaluation import ForecastEvaluation


class EvaluationRepository(Protocol):
    def save(self, evaluations: tuple[ForecastEvaluation, ...]) -> int: ...

    def latest(self, *, location_id: str) -> tuple[ForecastEvaluation, ...]: ...

    def get(
        self,
        *,
        location_id: str,
        valid_date: date,
    ) -> tuple[ForecastEvaluation, ...]: ...

    def summary(
        self,
        *,
        location_id: str,
        start_date: date,
        end_date: date,
    ) -> dict[str, float]: ...
