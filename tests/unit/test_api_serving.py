from __future__ import annotations

from datetime import UTC, date, datetime

from fastapi.testclient import TestClient

from weather_platform.api.app import (
    create_app,
    current_status,
    forecast_service,
    get_model_manager,
)
from weather_platform.application.system_status import SystemStatus
from weather_platform.domain.bootstrap import BootstrapPhase
from weather_platform.domain.forecast import (
    ConditionForecast,
    Forecast,
    ModelIdentity,
    TemperatureForecast,
    deterministic_forecast_run_id,
)
from weather_platform.domain.weather import Location, WeatherClass


class ReadyManager:
    ready = True

    def reload(self) -> None:
        return None


class FakeForecastService:
    def run(
        self,
        *,
        location: Location,
        issue_time: datetime,
        idempotency_key: str | None,
    ) -> Forecast:
        valid_date = date(2026, 7, 30)
        identity = ModelIdentity("model", "1", "run")
        return Forecast(
            run_id=deterministic_forecast_run_id(
                location_id=location.id,
                cutoff_time=issue_time,
                valid_date=valid_date,
                idempotency_key=idempotency_key,
            ),
            location=location,
            issue_time=issue_time,
            cutoff_time=issue_time,
            valid_date=valid_date,
            temperature=TemperatureForecast(10.0, 15.0, 20.0),
            wind_gust_max_mps=8.0,
            condition=ConditionForecast(
                WeatherClass.CLEAR,
                1.0,
                tuple(
                    (weather_class, 1.0 if weather_class is WeatherClass.CLEAR else 0.0)
                    for weather_class in WeatherClass
                ),
            ),
            models=(
                ("temperature", identity),
                ("wind-gust", identity),
                ("condition", identity),
            ),
            feature_contract_version="1",
            feature_dataset_hash="f" * 64,
        )


def test_api_creates_forecast_through_shared_use_case() -> None:
    application = create_app()
    application.dependency_overrides[current_status] = lambda: SystemStatus(
        BootstrapPhase.SERVING_READY,
        True,
        "ready",
    )
    application.dependency_overrides[get_model_manager] = ReadyManager
    application.dependency_overrides[forecast_service] = FakeForecastService
    client = TestClient(application)

    response = client.post(
        "/v1/forecasts",
        json={
            "idempotency_key": "fixture-key",
            "issue_time": datetime(2026, 7, 29, 15, 30, tzinfo=UTC).isoformat(),
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["valid_date"] == "2026-07-30"
    assert body["condition"]["label"] == "clear"
    assert set(body["models"]) == {"temperature", "wind-gust", "condition"}


def test_internal_reload_requires_service_token() -> None:
    application = create_app()
    application.dependency_overrides[get_model_manager] = ReadyManager
    client = TestClient(application)

    assert (
        client.post("/internal/models/reload", headers={"X-Service-Token": "wrong"}).status_code
        == 403
    )
    assert (
        client.post(
            "/internal/models/reload",
            headers={"X-Service-Token": "replace_for_non_local_use"},
        ).status_code
        == 204
    )
