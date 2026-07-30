from __future__ import annotations

from datetime import date

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from weather_platform.domain.evaluation import ForecastEvaluation
from weather_platform.domain.forecast import ModelIdentity
from weather_platform.infrastructure.database.models import (
    ForecastEvaluationModel,
    ForecastRunModel,
)


class SqlAlchemyEvaluationRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save(self, evaluations: tuple[ForecastEvaluation, ...]) -> int:
        if not evaluations:
            return 0
        base_insert = insert(ForecastEvaluationModel).values(
            [
                {
                    "forecast_run_id": item.forecast_run_id,
                    "registered_model": item.model.name,
                    "model_version": item.model.version,
                    "mlflow_run_id": item.model.run_id,
                    "valid_date": item.valid_date,
                    "target": item.target,
                    "actual": item.actual,
                    "prediction": item.prediction,
                    "error_fields": dict(item.error_fields),
                    "evaluated_at": item.evaluated_at,
                }
                for item in evaluations
            ]
        )
        statement = base_insert.on_conflict_do_update(
            constraint="uq_forecast_evaluations_target",
            set_={
                "actual": base_insert.excluded.actual,
                "prediction": base_insert.excluded.prediction,
                "error_fields": base_insert.excluded.error_fields,
                "evaluated_at": base_insert.excluded.evaluated_at,
            },
        ).returning(ForecastEvaluationModel.id)
        ids = self._session.execute(statement).scalars().all()
        self._session.commit()
        return len(ids)

    def latest(self, *, location_id: str) -> tuple[ForecastEvaluation, ...]:
        latest_date = self._session.execute(
            select(func.max(ForecastEvaluationModel.valid_date))
            .join(
                ForecastRunModel,
                ForecastRunModel.id == ForecastEvaluationModel.forecast_run_id,
            )
            .where(ForecastRunModel.location_id == location_id)
        ).scalar_one_or_none()
        if latest_date is None:
            return ()
        return self.get(location_id=location_id, valid_date=latest_date)

    def get(
        self,
        *,
        location_id: str,
        valid_date: date,
    ) -> tuple[ForecastEvaluation, ...]:
        rows = (
            self._session.execute(
                select(ForecastEvaluationModel)
                .join(
                    ForecastRunModel,
                    ForecastRunModel.id == ForecastEvaluationModel.forecast_run_id,
                )
                .where(ForecastRunModel.location_id == location_id)
                .where(ForecastEvaluationModel.valid_date == valid_date)
                .order_by(ForecastEvaluationModel.target)
            )
            .scalars()
            .all()
        )
        return tuple(_to_domain(row) for row in rows)

    def summary(
        self,
        *,
        location_id: str,
        start_date: date,
        end_date: date,
    ) -> dict[str, float]:
        rows = (
            self._session.execute(
                select(ForecastEvaluationModel)
                .join(
                    ForecastRunModel,
                    ForecastRunModel.id == ForecastEvaluationModel.forecast_run_id,
                )
                .where(ForecastRunModel.location_id == location_id)
                .where(ForecastEvaluationModel.valid_date >= start_date)
                .where(ForecastEvaluationModel.valid_date <= end_date)
            )
            .scalars()
            .all()
        )
        by_metric: dict[str, list[float]] = {}
        for row in rows:
            for metric, value in row.error_fields.items():
                by_metric.setdefault(f"{row.target}_{metric}", []).append(float(value))
        return {metric: sum(values) / len(values) for metric, values in sorted(by_metric.items())}

    def paired_version_losses(
        self,
        *,
        registered_model: str,
        champion_version: str,
        previous_version: str,
    ) -> tuple[np.ndarray, np.ndarray, date, date]:
        rows = (
            self._session.execute(
                select(ForecastEvaluationModel)
                .where(ForecastEvaluationModel.registered_model == registered_model)
                .where(
                    ForecastEvaluationModel.model_version.in_([champion_version, previous_version])
                )
                .order_by(ForecastEvaluationModel.valid_date)
            )
            .scalars()
            .all()
        )
        losses: dict[tuple[date, str], list[float]] = {}
        for row in rows:
            value = (
                1.0 - float(row.error_fields["correct"])
                if row.target == "weather_class"
                else float(row.error_fields["absolute_error"])
            )
            losses.setdefault((row.valid_date, row.model_version), []).append(value)
        common_dates = sorted(
            {valid_date for valid_date, version in losses if version == champion_version}
            & {valid_date for valid_date, version in losses if version == previous_version}
        )
        if not common_dates:
            raise ValueError("No common evaluation dates for champion and previous champion")
        champion = np.asarray(
            [
                sum(losses[(valid_date, champion_version)])
                / len(losses[(valid_date, champion_version)])
                for valid_date in common_dates
            ],
            dtype=float,
        )
        previous = np.asarray(
            [
                sum(losses[(valid_date, previous_version)])
                / len(losses[(valid_date, previous_version)])
                for valid_date in common_dates
            ],
            dtype=float,
        )
        return champion, previous, common_dates[0], common_dates[-1]


def _to_domain(row: ForecastEvaluationModel) -> ForecastEvaluation:
    return ForecastEvaluation(
        forecast_run_id=row.forecast_run_id,
        model=ModelIdentity(
            name=row.registered_model,
            version=row.model_version,
            run_id=row.mlflow_run_id,
        ),
        valid_date=row.valid_date,
        target=row.target,
        actual=row.actual,
        prediction=row.prediction,
        error_fields=tuple(sorted(row.error_fields.items())),
        evaluated_at=row.evaluated_at,
    )
