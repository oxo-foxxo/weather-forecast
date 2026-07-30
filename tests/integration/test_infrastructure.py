from __future__ import annotations

import os

import boto3
import pytest
from sqlalchemy import text

from weather_platform.config import load_settings
from weather_platform.infrastructure.database import create_session_factory

pytestmark = pytest.mark.integration


def test_migrated_database_and_object_storage_are_ready() -> None:
    if os.getenv("WEATHER_RUN_INTEGRATION") != "1":
        pytest.skip("Set WEATHER_RUN_INTEGRATION=1 to run infrastructure tests")
    settings = load_settings()
    with create_session_factory(settings.database)() as session:
        tables = {
            row[0]
            for row in session.execute(
                text("SELECT tablename FROM pg_catalog.pg_tables WHERE schemaname = 'public'")
            )
        }
    assert {
        "bootstrap_runs",
        "daily_actuals",
        "external_forecasts",
        "forecast_evaluations",
        "forecast_runs",
        "model_decisions",
        "model_forecasts",
        "weather_actuals_hourly",
    } <= tables
    client = boto3.client(
        "s3",
        endpoint_url=settings.object_storage.endpoint_url,
        aws_access_key_id=settings.object_storage.access_key,
        aws_secret_access_key=settings.object_storage.secret_key.get_secret_value(),
        region_name=settings.object_storage.region,
    )
    buckets = {item["Name"] for item in client.list_buckets()["Buckets"]}
    assert set(settings.object_storage.buckets) <= buckets
