"""Create operational weather platform schema.

Revision ID: 20260729_0001
Revises:
Create Date: 2026-07-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20260729_0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "locations",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("latitude", sa.Numeric(precision=8, scale=5), nullable=False),
        sa.Column("longitude", sa.Numeric(precision=8, scale=5), nullable=False),
        sa.Column("timezone", sa.String(length=64), nullable=False),
        sa.Column("active", sa.Boolean(), server_default="true", nullable=False),
        sa.CheckConstraint(
            "latitude BETWEEN -90 AND 90",
            name=op.f("ck_locations_latitude_range"),
        ),
        sa.CheckConstraint(
            "longitude BETWEEN -180 AND 180",
            name=op.f("ck_locations_longitude_range"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_locations"),
    )
    op.create_table(
        "bootstrap_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("phase", sa.String(length=32), nullable=False),
        sa.Column("configuration_hash", sa.String(length=64), nullable=False),
        sa.Column("history_start", sa.Date(), nullable=True),
        sa.Column("data_end", sa.Date(), nullable=True),
        sa.Column("dataset_fingerprints", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("completed_checkpoints", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("git_commit_sha", sa.String(length=64), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("error_details", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "phase IN ('UNINITIALIZED','INFRASTRUCTURE_READY','HISTORY_INGESTED',"
            "'DATA_VALIDATED','FEATURES_BUILT','MODELS_EVALUATED','MODELS_REGISTERED',"
            "'SERVING_READY','FAILED')",
            name=op.f("ck_bootstrap_runs_valid_phase"),
        ),
        sa.CheckConstraint(
            "status IN ('RUNNING','SUCCEEDED','FAILED')",
            name=op.f("ck_bootstrap_runs_valid_status"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_bootstrap_runs"),
    )
    op.create_index(
        "ix_bootstrap_runs_started_at",
        "bootstrap_runs",
        ["started_at"],
        unique=False,
    )
    op.create_table(
        "weather_actuals_hourly",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("location_id", sa.String(length=64), nullable=False),
        sa.Column("observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("temperature_2m", sa.Float(), nullable=True),
        sa.Column("apparent_temperature", sa.Float(), nullable=True),
        sa.Column("relative_humidity_2m", sa.Float(), nullable=True),
        sa.Column("dew_point_2m", sa.Float(), nullable=True),
        sa.Column("precipitation", sa.Float(), nullable=True),
        sa.Column("rain", sa.Float(), nullable=True),
        sa.Column("snowfall", sa.Float(), nullable=True),
        sa.Column("cloud_cover", sa.Float(), nullable=True),
        sa.Column("pressure_msl", sa.Float(), nullable=True),
        sa.Column("surface_pressure", sa.Float(), nullable=True),
        sa.Column("wind_speed_10m", sa.Float(), nullable=True),
        sa.Column("wind_direction_10m", sa.Float(), nullable=True),
        sa.Column("wind_gusts_10m", sa.Float(), nullable=True),
        sa.Column("visibility", sa.Float(), nullable=True),
        sa.Column("weather_code", sa.Integer(), nullable=True),
        sa.Column("shortwave_radiation", sa.Float(), nullable=True),
        sa.Column("is_day", sa.Boolean(), nullable=True),
        sa.Column(
            "ingestion_timestamp",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("raw_payload_uri", sa.Text(), nullable=False),
        sa.Column("source_version", sa.String(length=64), nullable=False),
        sa.Column("contract_version", sa.String(length=32), nullable=False),
        sa.CheckConstraint(
            "cloud_cover IS NULL OR cloud_cover BETWEEN 0 AND 100",
            name=op.f("ck_weather_actuals_hourly_cloud_cover_range"),
        ),
        sa.CheckConstraint(
            "relative_humidity_2m IS NULL OR relative_humidity_2m BETWEEN 0 AND 100",
            name=op.f("ck_weather_actuals_hourly_relative_humidity_range"),
        ),
        sa.ForeignKeyConstraint(
            ["location_id"],
            ["locations.id"],
            name="fk_weather_actuals_hourly_location_id_locations",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_weather_actuals_hourly"),
        sa.UniqueConstraint(
            "location_id",
            "observed_at",
            "provider",
            "contract_version",
            name="uq_weather_actuals_hourly_observation",
        ),
    )
    op.create_index(
        "ix_weather_actuals_hourly_location_observed",
        "weather_actuals_hourly",
        ["location_id", "observed_at"],
        unique=False,
    )
    op.create_table(
        "daily_actuals",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("location_id", sa.String(length=64), nullable=False),
        sa.Column("valid_date", sa.Date(), nullable=False),
        sa.Column("temperature_min", sa.Float(), nullable=False),
        sa.Column("temperature_mean", sa.Float(), nullable=False),
        sa.Column("temperature_max", sa.Float(), nullable=False),
        sa.Column("wind_gust_max", sa.Float(), nullable=False),
        sa.Column("weather_class", sa.String(length=32), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column(
            "calculated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("source_version", sa.String(length=64), nullable=False),
        sa.CheckConstraint(
            "temperature_min <= temperature_mean AND temperature_mean <= temperature_max",
            name=op.f("ck_daily_actuals_temperature_order"),
        ),
        sa.CheckConstraint(
            "wind_gust_max >= 0",
            name=op.f("ck_daily_actuals_wind_gust_nonnegative"),
        ),
        sa.ForeignKeyConstraint(
            ["location_id"],
            ["locations.id"],
            name="fk_daily_actuals_location_id_locations",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_daily_actuals"),
        sa.UniqueConstraint(
            "location_id",
            "valid_date",
            "provider",
            "source_version",
            name="uq_daily_actuals_source",
        ),
    )
    op.create_index(
        "ix_daily_actuals_location_date",
        "daily_actuals",
        ["location_id", "valid_date"],
        unique=False,
    )
    op.create_table(
        "forecast_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("issue_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("cutoff_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_date", sa.Date(), nullable=False),
        sa.Column("location_id", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("feature_dataset_hash", sa.String(length=64), nullable=False),
        sa.Column("feature_contract_version", sa.String(length=32), nullable=False),
        sa.Column("git_commit_sha", sa.String(length=64), nullable=False),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_summary", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "status IN ('PENDING','RUNNING','SUCCEEDED','FAILED')",
            name=op.f("ck_forecast_runs_valid_status"),
        ),
        sa.CheckConstraint(
            "valid_date > (issue_time AT TIME ZONE 'UTC')::date",
            name=op.f("ck_forecast_runs_future_date"),
        ),
        sa.ForeignKeyConstraint(
            ["location_id"],
            ["locations.id"],
            name="fk_forecast_runs_location_id_locations",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_forecast_runs"),
        sa.UniqueConstraint(
            "location_id",
            "valid_date",
            "cutoff_time",
            name="uq_forecast_runs_logical_run",
        ),
    )
    op.create_index(
        "ix_forecast_runs_location_valid_date",
        "forecast_runs",
        ["location_id", "valid_date"],
        unique=False,
    )
    op.create_table(
        "external_forecasts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("location_id", sa.String(length=64), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("provider_model", sa.String(length=128), nullable=False),
        sa.Column("issue_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_date", sa.Date(), nullable=False),
        sa.Column("lead_time_hours", sa.Integer(), nullable=False),
        sa.Column("target", sa.String(length=64), nullable=False),
        sa.Column("prediction", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("probabilities", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("raw_payload_uri", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["location_id"],
            ["locations.id"],
            name="fk_external_forecasts_location_id_locations",
            ondelete="RESTRICT",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_external_forecasts"),
        sa.UniqueConstraint(
            "location_id",
            "provider",
            "provider_model",
            "issue_time",
            "valid_date",
            "target",
            name="uq_external_forecasts_issued_target",
        ),
    )
    op.create_index(
        "ix_external_forecasts_valid_date",
        "external_forecasts",
        ["valid_date"],
        unique=False,
    )
    op.create_table(
        "model_forecasts",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("forecast_run_id", sa.Uuid(), nullable=False),
        sa.Column("registered_model", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=32), nullable=False),
        sa.Column("mlflow_run_id", sa.String(length=64), nullable=False),
        sa.Column("target", sa.String(length=64), nullable=False),
        sa.Column("prediction", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("probabilities", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("intervals", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("issue_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("valid_date", sa.Date(), nullable=False),
        sa.ForeignKeyConstraint(
            ["forecast_run_id"],
            ["forecast_runs.id"],
            name="fk_model_forecasts_forecast_run_id_forecast_runs",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_forecasts"),
        sa.UniqueConstraint(
            "forecast_run_id",
            "registered_model",
            "target",
            name="uq_model_forecasts_target",
        ),
    )
    op.create_index(
        "ix_model_forecasts_valid_date",
        "model_forecasts",
        ["valid_date"],
        unique=False,
    )
    op.create_table(
        "forecast_evaluations",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("forecast_run_id", sa.Uuid(), nullable=False),
        sa.Column("registered_model", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=32), nullable=False),
        sa.Column("mlflow_run_id", sa.String(length=64), nullable=False),
        sa.Column("valid_date", sa.Date(), nullable=False),
        sa.Column("target", sa.String(length=64), nullable=False),
        sa.Column("actual", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("prediction", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("error_fields", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "evaluated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["forecast_run_id"],
            ["forecast_runs.id"],
            name="fk_forecast_evaluations_forecast_run_id_forecast_runs",
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_forecast_evaluations"),
        sa.UniqueConstraint(
            "forecast_run_id",
            "registered_model",
            "target",
            name="uq_forecast_evaluations_target",
        ),
    )
    op.create_index(
        "ix_forecast_evaluations_valid_date",
        "forecast_evaluations",
        ["valid_date"],
        unique=False,
    )
    op.create_table(
        "model_decisions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("registered_model", sa.String(length=128), nullable=False),
        sa.Column("candidate_version", sa.String(length=32), nullable=True),
        sa.Column("current_champion_version", sa.String(length=32), nullable=True),
        sa.Column("decision_type", sa.String(length=64), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("evaluation_window_start", sa.Date(), nullable=True),
        sa.Column("evaluation_window_end", sa.Date(), nullable=True),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("confidence_interval", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name="pk_model_decisions"),
    )
    op.create_index(
        "ix_model_decisions_model_created",
        "model_decisions",
        ["registered_model", "created_at"],
        unique=False,
    )
    op.create_table(
        "data_quality_results",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("dataset", sa.String(length=128), nullable=False),
        sa.Column("check", sa.String(length=128), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("observed_value", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("threshold", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("interval_start", sa.DateTime(timezone=True), nullable=True),
        sa.Column("interval_end", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "checked_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("details", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint(
            "severity IN ('warning','quarantine','critical')",
            name=op.f("ck_data_quality_results_valid_severity"),
        ),
        sa.CheckConstraint(
            "status IN ('passed','failed','skipped')",
            name=op.f("ck_data_quality_results_valid_status"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_data_quality_results"),
    )
    op.create_index(
        "ix_data_quality_results_dataset_checked",
        "data_quality_results",
        ["dataset", "checked_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_data_quality_results_dataset_checked", table_name="data_quality_results")
    op.drop_table("data_quality_results")
    op.drop_index("ix_model_decisions_model_created", table_name="model_decisions")
    op.drop_table("model_decisions")
    op.drop_index("ix_forecast_evaluations_valid_date", table_name="forecast_evaluations")
    op.drop_table("forecast_evaluations")
    op.drop_index("ix_model_forecasts_valid_date", table_name="model_forecasts")
    op.drop_table("model_forecasts")
    op.drop_index("ix_external_forecasts_valid_date", table_name="external_forecasts")
    op.drop_table("external_forecasts")
    op.drop_index("ix_forecast_runs_location_valid_date", table_name="forecast_runs")
    op.drop_table("forecast_runs")
    op.drop_index("ix_daily_actuals_location_date", table_name="daily_actuals")
    op.drop_table("daily_actuals")
    op.drop_index(
        "ix_weather_actuals_hourly_location_observed",
        table_name="weather_actuals_hourly",
    )
    op.drop_table("weather_actuals_hourly")
    op.drop_index("ix_bootstrap_runs_started_at", table_name="bootstrap_runs")
    op.drop_table("bootstrap_runs")
    op.drop_table("locations")
