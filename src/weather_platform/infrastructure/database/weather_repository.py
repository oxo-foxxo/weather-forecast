from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from weather_platform.domain.data_quality import QualityResult
from weather_platform.domain.weather import DailyActual, HourlyWeather, WeatherClass
from weather_platform.infrastructure.database.models import (
    DailyActualModel,
    DataQualityResultModel,
    WeatherActualHourlyModel,
)


class SqlAlchemyWeatherActualsRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def has_complete_interval(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
        expected_hours: int,
    ) -> bool:
        return (
            self.interval_count(
                location_id=location_id,
                provider=provider,
                contract_version=contract_version,
                start=start,
                end_exclusive=end_exclusive,
            )
            == expected_hours
        )

    def interval_count(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
    ) -> int:
        statement = (
            select(func.count(WeatherActualHourlyModel.id))
            .where(WeatherActualHourlyModel.location_id == location_id)
            .where(WeatherActualHourlyModel.provider == provider)
            .where(WeatherActualHourlyModel.contract_version == contract_version)
            .where(WeatherActualHourlyModel.observed_at >= start)
            .where(WeatherActualHourlyModel.observed_at < end_exclusive)
        )
        return self._session.execute(statement).scalar_one()

    def upsert_hourly(
        self,
        rows: tuple[HourlyWeather, ...],
        *,
        raw_payload_uri: str,
        contract_version: str,
    ) -> int:
        if not rows:
            return 0
        values = [
            {
                "location_id": row.location_id,
                "observed_at": row.observed_at,
                "provider": row.provider,
                "temperature_2m": row.temperature_2m,
                "apparent_temperature": row.apparent_temperature,
                "relative_humidity_2m": row.relative_humidity_2m,
                "dew_point_2m": row.dew_point_2m,
                "precipitation": row.precipitation,
                "rain": row.rain,
                "snowfall": row.snowfall,
                "cloud_cover": row.cloud_cover,
                "pressure_msl": row.pressure_msl,
                "surface_pressure": row.surface_pressure,
                "wind_speed_10m": row.wind_speed_10m,
                "wind_direction_10m": row.wind_direction_10m,
                "wind_gusts_10m": row.wind_gusts_10m,
                "visibility": row.visibility,
                "weather_code": row.weather_code,
                "shortwave_radiation": row.shortwave_radiation,
                "is_day": row.is_day,
                "raw_payload_uri": raw_payload_uri,
                "source_version": row.source_version,
                "contract_version": contract_version,
            }
            for row in rows
        ]
        statement = (
            insert(WeatherActualHourlyModel)
            .values(values)
            .on_conflict_do_nothing(constraint="uq_weather_actuals_hourly_observation")
            .returning(WeatherActualHourlyModel.id)
        )
        inserted_ids = self._session.execute(statement).scalars().all()
        self._session.commit()
        return len(inserted_ids)

    def load_hourly(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
    ) -> tuple[HourlyWeather, ...]:
        statement = (
            select(WeatherActualHourlyModel)
            .where(WeatherActualHourlyModel.location_id == location_id)
            .where(WeatherActualHourlyModel.provider == provider)
            .where(WeatherActualHourlyModel.contract_version == contract_version)
            .where(WeatherActualHourlyModel.observed_at >= start)
            .where(WeatherActualHourlyModel.observed_at < end_exclusive)
            .order_by(WeatherActualHourlyModel.observed_at)
        )
        models = self._session.execute(statement).scalars().all()
        return tuple(
            HourlyWeather(
                location_id=model.location_id,
                observed_at=model.observed_at,
                provider=model.provider,
                temperature_2m=_required(model.temperature_2m, "temperature_2m"),
                apparent_temperature=_required(model.apparent_temperature, "apparent_temperature"),
                relative_humidity_2m=_required(model.relative_humidity_2m, "relative_humidity_2m"),
                dew_point_2m=_required(model.dew_point_2m, "dew_point_2m"),
                precipitation=_required(model.precipitation, "precipitation"),
                rain=_required(model.rain, "rain"),
                snowfall=_required(model.snowfall, "snowfall"),
                cloud_cover=_required(model.cloud_cover, "cloud_cover"),
                pressure_msl=_required(model.pressure_msl, "pressure_msl"),
                surface_pressure=_required(model.surface_pressure, "surface_pressure"),
                wind_speed_10m=_required(model.wind_speed_10m, "wind_speed_10m"),
                wind_direction_10m=_required(model.wind_direction_10m, "wind_direction_10m"),
                wind_gusts_10m=_required(model.wind_gusts_10m, "wind_gusts_10m"),
                visibility=model.visibility,
                weather_code=_required_int(model.weather_code, "weather_code"),
                shortwave_radiation=_required(model.shortwave_radiation, "shortwave_radiation"),
                is_day=_required_bool(model.is_day, "is_day"),
                source_version=model.source_version,
            )
            for model in models
        )


class SqlAlchemyDailyActualsRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def upsert_daily(self, rows: tuple[DailyActual, ...]) -> int:
        if not rows:
            return 0
        base_insert = insert(DailyActualModel).values(
            [
                {
                    "location_id": row.location_id,
                    "valid_date": row.valid_date,
                    "temperature_min": row.temperature_min,
                    "temperature_mean": row.temperature_mean,
                    "temperature_max": row.temperature_max,
                    "wind_gust_max": row.wind_gust_max,
                    "weather_class": row.weather_class,
                    "provider": row.provider,
                    "source_version": row.source_version,
                }
                for row in rows
            ]
        )
        statement = base_insert.on_conflict_do_update(
            constraint="uq_daily_actuals_source",
            set_={
                "temperature_min": base_insert.excluded.temperature_min,
                "temperature_mean": base_insert.excluded.temperature_mean,
                "temperature_max": base_insert.excluded.temperature_max,
                "wind_gust_max": base_insert.excluded.wind_gust_max,
                "weather_class": base_insert.excluded.weather_class,
                "calculated_at": func.now(),
            },
        ).returning(DailyActualModel.id)
        affected_ids = self._session.execute(statement).scalars().all()
        self._session.commit()
        return len(affected_ids)

    def load_daily(
        self,
        *,
        location_id: str,
        provider: str,
        start_date: date,
        end_date: date,
    ) -> tuple[DailyActual, ...]:
        statement = (
            select(DailyActualModel)
            .where(DailyActualModel.location_id == location_id)
            .where(DailyActualModel.provider == provider)
            .where(DailyActualModel.valid_date >= start_date)
            .where(DailyActualModel.valid_date <= end_date)
            .order_by(DailyActualModel.valid_date)
        )
        models = self._session.execute(statement).scalars().all()
        return tuple(
            DailyActual(
                location_id=model.location_id,
                valid_date=model.valid_date,
                temperature_min=model.temperature_min,
                temperature_mean=model.temperature_mean,
                temperature_max=model.temperature_max,
                wind_gust_max=model.wind_gust_max,
                weather_class=WeatherClass(model.weather_class),
                provider=model.provider,
                source_version=model.source_version,
            )
            for model in models
        )


class SqlAlchemyDataQualityRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def save(self, results: tuple[QualityResult, ...]) -> None:
        checked_at = datetime.now(UTC)
        self._session.add_all(
            [
                DataQualityResultModel(
                    dataset=result.dataset,
                    check=result.check,
                    severity=result.severity,
                    status=result.status,
                    observed_value=result.observed_value,
                    threshold=result.threshold,
                    interval_start=result.interval_start,
                    interval_end=result.interval_end,
                    checked_at=checked_at,
                    details=dict(result.details),
                )
                for result in results
            ]
        )
        self._session.commit()

    def has_critical_failures(self) -> bool:
        latest_successful_ingestion = self._session.execute(
            select(func.max(DataQualityResultModel.checked_at))
            .where(DataQualityResultModel.check == "expected_interval_coverage")
            .where(DataQualityResultModel.severity == "critical")
            .where(DataQualityResultModel.status == "passed")
        ).scalar_one()
        statement = (
            select(func.count(DataQualityResultModel.id))
            .where(DataQualityResultModel.severity == "critical")
            .where(DataQualityResultModel.status == "failed")
        )
        if latest_successful_ingestion is not None:
            statement = statement.where(
                DataQualityResultModel.checked_at > latest_successful_ingestion
            )
        return self._session.execute(statement).scalar_one() > 0


def _required(value: float | None, field: str) -> float:
    if value is None:
        raise ValueError(f"Persisted hourly weather field is null: {field}")
    return value


def _required_int(value: int | None, field: str) -> int:
    if value is None:
        raise ValueError(f"Persisted hourly weather field is null: {field}")
    return value


def _required_bool(value: bool | None, field: str) -> bool:
    if value is None:
        raise ValueError(f"Persisted hourly weather field is null: {field}")
    return value
