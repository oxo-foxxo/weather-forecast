from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime

import numpy as np
import pytest
from prometheus_client import generate_latest

from weather_platform.application.evaluation import EvaluateForecastService
from weather_platform.application.feature_snapshot import FeatureSnapshotReport
from weather_platform.application.forecasting import CreateForecastService
from weather_platform.application.ports.object_storage import ObjectReference
from weather_platform.domain.evaluation import ForecastEvaluation
from weather_platform.domain.forecast import Forecast, ModelIdentity
from weather_platform.domain.weather import DailyActual, Location, WeatherClass
from weather_platform.features.contract import FeatureVector
from weather_platform.modeling.types import ModelPredictions, TargetGroup
from weather_platform.monitoring import METRICS

pytestmark = pytest.mark.e2e


@dataclass
class MemoryForecasts:
    value: Forecast | None = None

    def save_complete(self, forecast: Forecast, *, git_commit_sha: str) -> Forecast:
        assert git_commit_sha
        self.value = forecast
        return forecast

    def latest(self, *, location_id: str) -> Forecast | None:
        return self.value if self.value and self.value.location.id == location_id else None

    def get(self, *, location_id: str, valid_date: date) -> Forecast | None:
        if (
            self.value
            and self.value.location.id == location_id
            and self.value.valid_date == valid_date
        ):
            return self.value
        return None


class FixtureFeatures:
    def run(
        self,
        *,
        location: Location,
        provider: str,
        cutoff_time: datetime,
        valid_date: date,
    ) -> FeatureSnapshotReport:
        del location, provider
        vector = FeatureVector(
            contract_version="1",
            cutoff_time=cutoff_time,
            feature_timestamp=cutoff_time,
            valid_date=valid_date,
            values=(("temperature_2m_latest", 10.0),),
        )
        return FeatureSnapshotReport(
            vector=vector,
            fingerprint="f" * 64,
            object_reference=ObjectReference(
                "weather-features",
                "fixture/features.parquet",
                "s3://weather-features/fixture/features.parquet",
                "e" * 64,
            ),
        )


class FixtureChampions:
    ready = True

    def reload(self) -> None:
        return None

    def predict(
        self,
        target_group: TargetGroup,
        vector: FeatureVector,
    ) -> tuple[ModelIdentity, ModelPredictions]:
        del vector
        identity = ModelIdentity(
            target_group.registered_model_name, "1", f"run-{target_group.value}"
        )
        if target_group is TargetGroup.TEMPERATURE:
            return identity, ModelPredictions(np.asarray([[8.0, 12.0, 16.0]]))
        if target_group is TargetGroup.WIND_GUST:
            return identity, ModelPredictions(np.asarray([7.0]))
        classes = tuple(item.value for item in WeatherClass)
        probabilities = np.asarray([[0.7, 0.1, 0.05, 0.05, 0.05, 0.05]])
        return identity, ModelPredictions(np.asarray(["clear"]), probabilities, classes)


@dataclass
class FixtureActuals:
    value: DailyActual

    def load_daily(
        self,
        *,
        location_id: str,
        provider: str,
        start_date: date,
        end_date: date,
    ) -> tuple[DailyActual, ...]:
        del location_id, provider
        return (self.value,) if start_date <= self.value.valid_date <= end_date else ()

    def upsert_daily(self, rows: tuple[DailyActual, ...]) -> int:
        return len(rows)


@dataclass
class MemoryEvaluations:
    values: tuple[ForecastEvaluation, ...] = field(default_factory=tuple)

    def save(self, evaluations: tuple[ForecastEvaluation, ...]) -> int:
        self.values = evaluations
        return len(evaluations)

    def latest(self, *, location_id: str) -> tuple[ForecastEvaluation, ...]:
        del location_id
        return self.values

    def get(
        self,
        *,
        location_id: str,
        valid_date: date,
    ) -> tuple[ForecastEvaluation, ...]:
        del location_id
        return tuple(item for item in self.values if item.valid_date == valid_date)

    def summary(
        self,
        *,
        location_id: str,
        start_date: date,
        end_date: date,
    ) -> dict[str, float]:
        del location_id, start_date, end_date
        return {"rows": float(len(self.values))}


def test_fixture_forecast_persistence_evaluation_and_metrics() -> None:
    location = Location("moscow", "Moscow", 55.7558, 37.6173, "Europe/Moscow")
    issue_time = datetime(2026, 7, 29, 15, 30, tzinfo=UTC)
    forecasts = MemoryForecasts()
    forecast = CreateForecastService(
        features=FixtureFeatures(),
        champions=FixtureChampions(),
        forecasts=forecasts,
        git_commit_sha="fixture",
    ).run(location=location, issue_time=issue_time, idempotency_key="fixture")
    evaluations = MemoryEvaluations()
    rows = EvaluateForecastService(
        forecasts=forecasts,
        actuals=FixtureActuals(
            DailyActual(
                location_id="moscow",
                valid_date=forecast.valid_date,
                temperature_min=8.0,
                temperature_mean=12.0,
                temperature_max=16.0,
                wind_gust_max=7.0,
                weather_class=WeatherClass.CLEAR,
                provider="fixture",
                source_version="1",
            )
        ),
        evaluations=evaluations,
    ).run(
        location_id="moscow",
        provider="fixture",
        valid_date=forecast.valid_date,
    )

    assert forecasts.latest(location_id="moscow") == forecast
    assert len(rows) == 5
    assert all(dict(item.error_fields).get("absolute_error", 0.0) == 0 for item in rows)
    METRICS.forecast_created_timestamp.set(forecast.issue_time.timestamp())
    assert b"weather_forecast_created_timestamp" in generate_latest()
