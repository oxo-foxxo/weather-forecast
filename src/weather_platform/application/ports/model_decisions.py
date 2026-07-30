from __future__ import annotations

from datetime import date
from typing import Protocol


class ModelDecisionRepository(Protocol):
    def save_decision(
        self,
        *,
        registered_model: str,
        candidate_version: str | None,
        current_champion_version: str | None,
        decision_type: str,
        reason: str,
        evaluation_window_start: date | None,
        evaluation_window_end: date | None,
        metrics: dict[str, float],
        confidence_interval: dict[str, float] | None = None,
    ) -> None: ...
