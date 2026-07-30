import pytest
from fastapi.testclient import TestClient

from weather_platform.api.app import create_app, current_status
from weather_platform.application.system_status import SystemStatus
from weather_platform.domain.bootstrap import BootstrapPhase


def test_startup_initializes_serving_state(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []
    monkeypatch.setattr(
        "weather_platform.api.app.initialize_serving_state",
        lambda: calls.append(True),
    )

    with TestClient(create_app()):
        pass

    assert calls == [True]


def test_liveness_does_not_depend_on_models() -> None:
    client = TestClient(create_app())
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_forecast_returns_structured_503_before_ml_bootstrap() -> None:
    application = create_app()
    application.dependency_overrides[current_status] = lambda: SystemStatus(
        BootstrapPhase.INFRASTRUCTURE_READY,
        False,
        "ML bootstrap has not reached SERVING_READY",
    )
    client = TestClient(application)
    response = client.post(
        "/v1/forecasts",
        json={"idempotency_key": "fixture-key-001"},
    )
    assert response.status_code == 503
    assert response.json()["code"] == "ModelNotInitialized"
    assert response.json()["phase"] == "INFRASTRUCTURE_READY"
