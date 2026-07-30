from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import Select, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from weather_platform.domain.forecast import (
    ConditionForecast,
    Forecast,
    ModelIdentity,
    TemperatureForecast,
)
from weather_platform.domain.weather import Location, WeatherClass
from weather_platform.infrastructure.database.models import (
    ForecastRunModel,
    LocationModel,
    ModelForecastModel,
)


class SqlAlchemyForecastRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save_complete(self, forecast: Forecast, *, git_commit_sha: str) -> Forecast:
        existing = self._by_id(forecast.run_id)
        if existing is not None:
            return existing
        run = ForecastRunModel(
            id=forecast.run_id,
            issue_time=forecast.issue_time,
            cutoff_time=forecast.cutoff_time,
            valid_date=forecast.valid_date,
            location_id=forecast.location.id,
            status="SUCCEEDED",
            feature_dataset_hash=forecast.feature_dataset_hash,
            feature_contract_version=forecast.feature_contract_version,
            git_commit_sha=git_commit_sha,
            finished_at=datetime.now(forecast.issue_time.tzinfo),
        )
        identities = dict(forecast.models)
        rows = [
            self._prediction_row(
                forecast,
                identity=identities["temperature"],
                target="temperature_min",
                prediction=forecast.temperature.minimum,
            ),
            self._prediction_row(
                forecast,
                identity=identities["temperature"],
                target="temperature_mean",
                prediction=forecast.temperature.mean,
            ),
            self._prediction_row(
                forecast,
                identity=identities["temperature"],
                target="temperature_max",
                prediction=forecast.temperature.maximum,
            ),
            self._prediction_row(
                forecast,
                identity=identities["wind-gust"],
                target="wind_gust_max",
                prediction=forecast.wind_gust_max_mps,
            ),
            self._prediction_row(
                forecast,
                identity=identities["condition"],
                target="weather_class",
                prediction=forecast.condition.label.value,
                probabilities={
                    label.value: probability
                    for label, probability in forecast.condition.probabilities
                },
            ),
        ]
        self._session.add(run)
        self._session.add_all(rows)
        try:
            self._session.commit()
        except IntegrityError:
            self._session.rollback()
            existing = self.get(
                location_id=forecast.location.id,
                valid_date=forecast.valid_date,
            )
            if existing is None:
                raise
            return existing
        return forecast

    def latest(self, *, location_id: str) -> Forecast | None:
        statement: Select[tuple[ForecastRunModel]] = (
            select(ForecastRunModel)
            .where(ForecastRunModel.location_id == location_id)
            .where(ForecastRunModel.status == "SUCCEEDED")
            .order_by(ForecastRunModel.valid_date.desc(), ForecastRunModel.finished_at.desc())
            .limit(1)
        )
        run = self._session.execute(statement).scalar_one_or_none()
        return self._assemble(run)

    def get(self, *, location_id: str, valid_date: date) -> Forecast | None:
        statement: Select[tuple[ForecastRunModel]] = (
            select(ForecastRunModel)
            .where(ForecastRunModel.location_id == location_id)
            .where(ForecastRunModel.valid_date == valid_date)
            .where(ForecastRunModel.status == "SUCCEEDED")
            .order_by(ForecastRunModel.finished_at.desc())
            .limit(1)
        )
        run = self._session.execute(statement).scalar_one_or_none()
        return self._assemble(run)

    def _by_id(self, run_id: object) -> Forecast | None:
        run = self._session.get(ForecastRunModel, run_id)
        return self._assemble(run)

    def _assemble(self, run: ForecastRunModel | None) -> Forecast | None:
        if run is None:
            return None
        location_model = self._session.get(LocationModel, run.location_id)
        if location_model is None:
            raise RuntimeError(f"Forecast location is absent: {run.location_id}")
        rows = (
            self._session.execute(
                select(ModelForecastModel)
                .where(ModelForecastModel.forecast_run_id == run.id)
                .order_by(ModelForecastModel.id)
            )
            .scalars()
            .all()
        )
        by_target = {row.target: row for row in rows}
        expected = {
            "temperature_min",
            "temperature_mean",
            "temperature_max",
            "wind_gust_max",
            "weather_class",
        }
        if set(by_target) != expected:
            raise RuntimeError(f"Persisted forecast {run.id} is incomplete")
        condition_row = by_target["weather_class"]
        probabilities = condition_row.probabilities or {}
        condition_label = WeatherClass(str(condition_row.prediction))
        identities = {
            "temperature": _identity(by_target["temperature_mean"]),
            "wind-gust": _identity(by_target["wind_gust_max"]),
            "condition": _identity(condition_row),
        }
        return Forecast(
            run_id=run.id,
            location=Location(
                id=location_model.id,
                name=location_model.name,
                latitude=float(location_model.latitude),
                longitude=float(location_model.longitude),
                timezone=location_model.timezone,
            ),
            issue_time=run.issue_time,
            cutoff_time=run.cutoff_time,
            valid_date=run.valid_date,
            temperature=TemperatureForecast(
                minimum=float(by_target["temperature_min"].prediction),
                mean=float(by_target["temperature_mean"].prediction),
                maximum=float(by_target["temperature_max"].prediction),
            ),
            wind_gust_max_mps=float(by_target["wind_gust_max"].prediction),
            condition=ConditionForecast(
                label=condition_label,
                confidence=probabilities[condition_label.value],
                probabilities=tuple(
                    (weather_class, probabilities[weather_class.value])
                    for weather_class in WeatherClass
                ),
            ),
            models=tuple(sorted(identities.items())),
            feature_contract_version=run.feature_contract_version,
            feature_dataset_hash=run.feature_dataset_hash,
        )

    @staticmethod
    def _prediction_row(
        forecast: Forecast,
        *,
        identity: ModelIdentity,
        target: str,
        prediction: float | str,
        probabilities: dict[str, float] | None = None,
    ) -> ModelForecastModel:
        return ModelForecastModel(
            forecast_run_id=forecast.run_id,
            registered_model=identity.name,
            model_version=identity.version,
            mlflow_run_id=identity.run_id,
            target=target,
            prediction=prediction,
            probabilities=probabilities,
            issue_time=forecast.issue_time,
            valid_date=forecast.valid_date,
        )


def _identity(row: ModelForecastModel) -> ModelIdentity:
    return ModelIdentity(
        name=row.registered_model,
        version=row.model_version,
        run_id=row.mlflow_run_id,
    )
