from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client import generate_latest

from weather_platform.api.app import create_app
from weather_platform.monitoring import METRICS
from weather_platform.monitoring.drift import categorical_drift, numerical_drift


def test_numerical_drift_detects_distribution_shift() -> None:
    reference = np.linspace(0, 1, 100)
    current = np.linspace(2, 3, 100)

    drift = numerical_drift(reference, current)

    assert drift.psi > 0
    assert drift.ks_statistic == pytest.approx(1.0)
    assert drift.mean_shift > 1


def test_categorical_drift_reports_unknown_categories() -> None:
    drift = categorical_drift(
        np.asarray(["clear", "clear", "rain"]),
        np.asarray(["rain", "hail", "hail"]),
        known_categories=("clear", "rain"),
    )

    assert drift.jensen_shannon_divergence > 0
    assert drift.unknown_category_ratio == pytest.approx(2 / 3)


def test_metrics_and_request_id_are_exposed() -> None:
    client = TestClient(create_app())

    response = client.get("/health/live", headers={"X-Request-ID": "request-fixture"})
    metrics = generate_latest().decode()

    assert response.headers["X-Request-ID"] == "request-fixture"
    assert "weather_api_requests_total" in metrics
    assert "weather_model_promotion_total" in metrics
    assert METRICS is not None
