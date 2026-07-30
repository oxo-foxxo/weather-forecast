from __future__ import annotations

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from weather_platform.application.ports.benchmark_repository import IssuedBenchmarkForecast
from weather_platform.application.ports.weather_sources import AnalystForecast
from weather_platform.infrastructure.database.models import ExternalForecastModel


class SqlAlchemyBenchmarkRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save_analyst_forecasts(
        self,
        forecasts: tuple[AnalystForecast, ...],
        *,
        raw_payload_uri: str,
    ) -> int:
        if not forecasts:
            return 0
        statement = (
            insert(ExternalForecastModel)
            .values(
                [
                    {
                        "location_id": item.location_id,
                        "provider": "analyst",
                        "provider_model": item.model_version or item.source_id,
                        "issue_time": item.issue_time,
                        "valid_date": item.valid_date,
                        "lead_time_hours": (item.valid_date - item.issue_time.date()).days * 24,
                        "target": item.target,
                        "prediction": item.predicted_value,
                        "probabilities": (
                            dict(item.probabilities) if item.probabilities is not None else None
                        ),
                        "raw_payload_uri": raw_payload_uri,
                    }
                    for item in forecasts
                ]
            )
            .on_conflict_do_nothing(constraint="uq_external_forecasts_issued_target")
            .returning(ExternalForecastModel.id)
        )
        inserted = len(self._session.execute(statement).scalars().all())
        self._session.commit()
        return inserted

    def save_external_forecasts(
        self,
        forecasts: tuple[IssuedBenchmarkForecast, ...],
        *,
        raw_payload_uri: str,
    ) -> int:
        if not forecasts:
            return 0
        statement = (
            insert(ExternalForecastModel)
            .values(
                [
                    {
                        "location_id": item.location_id,
                        "provider": item.provider,
                        "provider_model": item.provider_model,
                        "issue_time": item.issue_time,
                        "valid_date": item.valid_date,
                        "lead_time_hours": item.lead_time_hours,
                        "target": item.target,
                        "prediction": item.prediction,
                        "probabilities": (
                            dict(item.probabilities) if item.probabilities is not None else None
                        ),
                        "raw_payload_uri": raw_payload_uri,
                    }
                    for item in forecasts
                ]
            )
            .on_conflict_do_nothing(constraint="uq_external_forecasts_issued_target")
            .returning(ExternalForecastModel.id)
        )
        inserted = len(self._session.execute(statement).scalars().all())
        self._session.commit()
        return inserted
