from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from uuid import UUID

import numpy as np

from weather_platform.application.feature_snapshot import FeatureSnapshotReport
from weather_platform.application.forecasting import CreateForecastService
from weather_platform.application.ports.object_storage import ObjectReference
from weather_platform.domain.forecast import Forecast, ModelIdentity
from weather_platform.domain.weather import Location
from weather_platform.features.contract import FeatureVector
from weather_platform.modeling.training.selection import CONDITION_LABELS
from weather_platform.modeling.types import ModelPredictions, TargetGroup


class FakeFeatures:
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
            values=(("temperature_latest", 10.0),),
        )
        return FeatureSnapshotReport(
            vector=vector,
            fingerprint="f" * 64,
            object_reference=ObjectReference(
                bucket="weather-features",
                key="fixture.parquet",
                uri="s3://weather-features/fixture.parquet",
                sha256="f" * 64,
            ),
        )


class FakeChampions:
    ready = True

    def predict(
        self,
        target_group: TargetGroup,
        vector: FeatureVector,
    ) -> tuple[ModelIdentity, ModelPredictions]:
        del vector
        identity = ModelIdentity(
            target_group.registered_model_name,
            "1",
            f"{target_group.value}-run",
        )
        if target_group is TargetGroup.TEMPERATURE:
            return identity, ModelPredictions(np.asarray([[12.0, 8.0, 10.0]]))
        if target_group is TargetGroup.WIND_GUST:
            return identity, ModelPredictions(np.asarray([-2.0]))
        return identity, ModelPredictions(
            np.asarray(["rain"]),
            probabilities=np.asarray([[0.1, 0.1, 0.0, 0.7, 0.1, 0.0]]),
            classes=CONDITION_LABELS,
        )

    def reload(self) -> None:
        return None


@dataclass
class FakeForecasts:
    forecast: Forecast | None = None

    def save_complete(self, forecast: Forecast, *, git_commit_sha: str) -> Forecast:
        assert git_commit_sha == "git"
        self.forecast = forecast
        return forecast

    def latest(self, *, location_id: str) -> Forecast | None:
        del location_id
        return self.forecast

    def get(self, *, location_id: str, valid_date: date) -> Forecast | None:
        del location_id, valid_date
        return self.forecast


def test_forecast_use_case_is_complete_and_deterministic() -> None:
    repository = FakeForecasts()
    service = CreateForecastService(
        features=FakeFeatures(),
        champions=FakeChampions(),
        forecasts=repository,
        git_commit_sha="git",
    )
    location = Location("moscow", "Moscow", 55.7558, 37.6173, "Europe/Moscow")
    issue_time = datetime(2026, 7, 29, 15, 30, tzinfo=UTC)

    first = service.run(
        location=location,
        issue_time=issue_time,
        idempotency_key="fixture-key",
    )
    second = service.run(
        location=location,
        issue_time=issue_time,
        idempotency_key="fixture-key",
    )

    assert isinstance(first.run_id, UUID)
    assert first.run_id == second.run_id
    assert first.valid_date == date(2026, 7, 30)
    assert first.temperature.minimum == 8.0
    assert first.temperature.maximum == 12.0
    assert first.wind_gust_max_mps == 0.0
    assert first.condition.label.value == "rain"
    assert len(first.models) == 3
