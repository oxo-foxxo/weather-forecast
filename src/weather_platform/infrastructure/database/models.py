from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from weather_platform.infrastructure.database.base import Base


class LocationModel(Base):
    __tablename__ = "locations"
    __table_args__ = (
        CheckConstraint("latitude BETWEEN -90 AND 90", name="latitude_range"),
        CheckConstraint("longitude BETWEEN -180 AND 180", name="longitude_range"),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    latitude: Mapped[Decimal] = mapped_column(Numeric(8, 5), nullable=False)
    longitude: Mapped[Decimal] = mapped_column(Numeric(8, 5), nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="true")


class WeatherActualHourlyModel(Base):
    __tablename__ = "weather_actuals_hourly"
    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "observed_at",
            "provider",
            "contract_version",
            name="uq_weather_actuals_hourly_observation",
        ),
        CheckConstraint(
            "relative_humidity_2m IS NULL OR relative_humidity_2m BETWEEN 0 AND 100",
            name="relative_humidity_range",
        ),
        CheckConstraint(
            "cloud_cover IS NULL OR cloud_cover BETWEEN 0 AND 100",
            name="cloud_cover_range",
        ),
        Index("ix_weather_actuals_hourly_location_observed", "location_id", "observed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_id: Mapped[str] = mapped_column(
        ForeignKey("locations.id", ondelete="RESTRICT"), nullable=False
    )
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    temperature_2m: Mapped[float | None] = mapped_column(Float)
    apparent_temperature: Mapped[float | None] = mapped_column(Float)
    relative_humidity_2m: Mapped[float | None] = mapped_column(Float)
    dew_point_2m: Mapped[float | None] = mapped_column(Float)
    precipitation: Mapped[float | None] = mapped_column(Float)
    rain: Mapped[float | None] = mapped_column(Float)
    snowfall: Mapped[float | None] = mapped_column(Float)
    cloud_cover: Mapped[float | None] = mapped_column(Float)
    pressure_msl: Mapped[float | None] = mapped_column(Float)
    surface_pressure: Mapped[float | None] = mapped_column(Float)
    wind_speed_10m: Mapped[float | None] = mapped_column(Float)
    wind_direction_10m: Mapped[float | None] = mapped_column(Float)
    wind_gusts_10m: Mapped[float | None] = mapped_column(Float)
    visibility: Mapped[float | None] = mapped_column(Float)
    weather_code: Mapped[int | None] = mapped_column(Integer)
    shortwave_radiation: Mapped[float | None] = mapped_column(Float)
    is_day: Mapped[bool | None] = mapped_column(Boolean)
    ingestion_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    raw_payload_uri: Mapped[str] = mapped_column(Text, nullable=False)
    source_version: Mapped[str] = mapped_column(String(64), nullable=False)
    contract_version: Mapped[str] = mapped_column(String(32), nullable=False)


class DailyActualModel(Base):
    __tablename__ = "daily_actuals"
    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "valid_date",
            "provider",
            "source_version",
            name="uq_daily_actuals_source",
        ),
        CheckConstraint(
            "temperature_min <= temperature_mean AND temperature_mean <= temperature_max",
            name="temperature_order",
        ),
        CheckConstraint("wind_gust_max >= 0", name="wind_gust_nonnegative"),
        Index("ix_daily_actuals_location_date", "location_id", "valid_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_id: Mapped[str] = mapped_column(
        ForeignKey("locations.id", ondelete="RESTRICT"), nullable=False
    )
    valid_date: Mapped[date] = mapped_column(Date, nullable=False)
    temperature_min: Mapped[float] = mapped_column(Float, nullable=False)
    temperature_mean: Mapped[float] = mapped_column(Float, nullable=False)
    temperature_max: Mapped[float] = mapped_column(Float, nullable=False)
    wind_gust_max: Mapped[float] = mapped_column(Float, nullable=False)
    weather_class: Mapped[str] = mapped_column(String(32), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    calculated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    source_version: Mapped[str] = mapped_column(String(64), nullable=False)


class BootstrapRunModel(Base):
    __tablename__ = "bootstrap_runs"
    __table_args__ = (
        CheckConstraint(
            "phase IN ('UNINITIALIZED','INFRASTRUCTURE_READY','HISTORY_INGESTED',"
            "'DATA_VALIDATED','FEATURES_BUILT','MODELS_EVALUATED','MODELS_REGISTERED',"
            "'SERVING_READY','FAILED')",
            name="valid_phase",
        ),
        CheckConstraint(
            "status IN ('RUNNING','SUCCEEDED','FAILED')",
            name="valid_status",
        ),
        Index("ix_bootstrap_runs_started_at", "started_at"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    phase: Mapped[str] = mapped_column(String(32), nullable=False)
    configuration_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    history_start: Mapped[date | None] = mapped_column(Date)
    data_end: Mapped[date | None] = mapped_column(Date)
    dataset_fingerprints: Mapped[dict[str, str]] = mapped_column(
        JSONB, nullable=False, default=dict
    )
    completed_checkpoints: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list)
    git_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )
    error_details: Mapped[str | None] = mapped_column(Text)


class ForecastRunModel(Base):
    __tablename__ = "forecast_runs"
    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "valid_date",
            "cutoff_time",
            name="uq_forecast_runs_logical_run",
        ),
        CheckConstraint(
            "status IN ('PENDING','RUNNING','SUCCEEDED','FAILED')",
            name="valid_status",
        ),
        CheckConstraint("valid_date > (issue_time AT TIME ZONE 'UTC')::date", name="future_date"),
        Index("ix_forecast_runs_location_valid_date", "location_id", "valid_date"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    issue_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    cutoff_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    valid_date: Mapped[date] = mapped_column(Date, nullable=False)
    location_id: Mapped[str] = mapped_column(
        ForeignKey("locations.id", ondelete="RESTRICT"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    feature_dataset_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_contract_version: Mapped[str] = mapped_column(String(32), nullable=False)
    git_commit_sha: Mapped[str] = mapped_column(String(64), nullable=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    error_summary: Mapped[str | None] = mapped_column(Text)


class ModelForecastModel(Base):
    __tablename__ = "model_forecasts"
    __table_args__ = (
        UniqueConstraint(
            "forecast_run_id",
            "registered_model",
            "target",
            name="uq_model_forecasts_target",
        ),
        Index("ix_model_forecasts_valid_date", "valid_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    forecast_run_id: Mapped[UUID] = mapped_column(
        ForeignKey("forecast_runs.id", ondelete="CASCADE"), nullable=False
    )
    registered_model: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    mlflow_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    target: Mapped[str] = mapped_column(String(64), nullable=False)
    prediction: Mapped[float | str] = mapped_column(JSONB, nullable=False)
    probabilities: Mapped[dict[str, float] | None] = mapped_column(JSONB)
    intervals: Mapped[dict[str, float] | None] = mapped_column(JSONB)
    issue_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    valid_date: Mapped[date] = mapped_column(Date, nullable=False)


class ExternalForecastModel(Base):
    __tablename__ = "external_forecasts"
    __table_args__ = (
        UniqueConstraint(
            "location_id",
            "provider",
            "provider_model",
            "issue_time",
            "valid_date",
            "target",
            name="uq_external_forecasts_issued_target",
        ),
        Index("ix_external_forecasts_valid_date", "valid_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    location_id: Mapped[str] = mapped_column(
        ForeignKey("locations.id", ondelete="RESTRICT"), nullable=False
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    provider_model: Mapped[str] = mapped_column(String(128), nullable=False)
    issue_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    valid_date: Mapped[date] = mapped_column(Date, nullable=False)
    lead_time_hours: Mapped[int] = mapped_column(Integer, nullable=False)
    target: Mapped[str] = mapped_column(String(64), nullable=False)
    prediction: Mapped[float | str] = mapped_column(JSONB, nullable=False)
    probabilities: Mapped[dict[str, float] | None] = mapped_column(JSONB)
    raw_payload_uri: Mapped[str] = mapped_column(Text, nullable=False)


class ForecastEvaluationModel(Base):
    __tablename__ = "forecast_evaluations"
    __table_args__ = (
        UniqueConstraint(
            "forecast_run_id",
            "registered_model",
            "target",
            name="uq_forecast_evaluations_target",
        ),
        Index("ix_forecast_evaluations_valid_date", "valid_date"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    forecast_run_id: Mapped[UUID] = mapped_column(
        ForeignKey("forecast_runs.id", ondelete="CASCADE"), nullable=False
    )
    registered_model: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)
    mlflow_run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    valid_date: Mapped[date] = mapped_column(Date, nullable=False)
    target: Mapped[str] = mapped_column(String(64), nullable=False)
    actual: Mapped[float | str] = mapped_column(JSONB, nullable=False)
    prediction: Mapped[float | str] = mapped_column(JSONB, nullable=False)
    error_fields: Mapped[dict[str, float]] = mapped_column(JSONB, nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ModelDecisionModel(Base):
    __tablename__ = "model_decisions"
    __table_args__ = (Index("ix_model_decisions_model_created", "registered_model", "created_at"),)

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    registered_model: Mapped[str] = mapped_column(String(128), nullable=False)
    candidate_version: Mapped[str | None] = mapped_column(String(32))
    current_champion_version: Mapped[str | None] = mapped_column(String(32))
    decision_type: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    evaluation_window_start: Mapped[date | None] = mapped_column(Date)
    evaluation_window_end: Mapped[date | None] = mapped_column(Date)
    metrics: Mapped[dict[str, float]] = mapped_column(JSONB, nullable=False)
    confidence_interval: Mapped[dict[str, float] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class DataQualityResultModel(Base):
    __tablename__ = "data_quality_results"
    __table_args__ = (
        CheckConstraint(
            "severity IN ('warning','quarantine','critical')",
            name="valid_severity",
        ),
        CheckConstraint(
            "status IN ('passed','failed','skipped')",
            name="valid_status",
        ),
        Index("ix_data_quality_results_dataset_checked", "dataset", "checked_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset: Mapped[str] = mapped_column(String(128), nullable=False)
    check: Mapped[str] = mapped_column(String(128), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    observed_value: Mapped[float | str | None] = mapped_column(JSONB)
    threshold: Mapped[float | str | None] = mapped_column(JSONB)
    interval_start: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    interval_end: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    details: Mapped[dict[str, object]] = mapped_column(JSONB, nullable=False)
