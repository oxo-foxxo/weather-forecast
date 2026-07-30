from __future__ import annotations

from datetime import date

from sqlalchemy.orm import Session

from weather_platform.infrastructure.database.models import ModelDecisionModel


class SqlAlchemyModelDecisionRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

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
    ) -> None:
        self._session.add(
            ModelDecisionModel(
                registered_model=registered_model,
                candidate_version=candidate_version,
                current_champion_version=current_champion_version,
                decision_type=decision_type,
                reason=reason,
                evaluation_window_start=evaluation_window_start,
                evaluation_window_end=evaluation_window_end,
                metrics=metrics,
                confidence_interval=confidence_interval,
            )
        )
        self._session.commit()
