from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np

from weather_platform.application.ports.champion_models import ChampionModels
from weather_platform.application.ports.features import FeatureSnapshotBuilder
from weather_platform.application.ports.forecast_repository import ForecastRepository
from weather_platform.domain.forecast import (
    ConditionForecast,
    Forecast,
    TemperatureForecast,
    deterministic_forecast_run_id,
)
from weather_platform.domain.weather import Location, WeatherClass
from weather_platform.modeling.training.selection import CONDITION_LABELS
from weather_platform.modeling.types import TargetGroup


class ModelNotInitialized(RuntimeError):
    pass


class CreateForecastService:
    def __init__(
        self,
        *,
        features: FeatureSnapshotBuilder,
        champions: ChampionModels,
        forecasts: ForecastRepository,
        git_commit_sha: str,
    ) -> None:
        self._features = features
        self._champions = champions
        self._forecasts = forecasts
        self._git_commit_sha = git_commit_sha

    def run(
        self,
        *,
        location: Location,
        issue_time: datetime,
        idempotency_key: str | None = None,
    ) -> Forecast:
        if issue_time.tzinfo is None or issue_time.utcoffset() is None:
            raise ValueError("Forecast issue time must be timezone-aware")
        if not self._champions.ready:
            raise ModelNotInitialized("Three champion models are not loaded")
        local_issue = issue_time.astimezone(ZoneInfo(location.timezone))
        valid_date = local_issue.date() + timedelta(days=1)
        snapshot = self._features.run(
            location=location,
            provider="open_meteo",
            cutoff_time=issue_time,
            valid_date=valid_date,
        )
        temperature_identity, temperature_predictions = self._champions.predict(
            TargetGroup.TEMPERATURE,
            snapshot.vector,
        )
        wind_identity, wind_predictions = self._champions.predict(
            TargetGroup.WIND_GUST,
            snapshot.vector,
        )
        condition_identity, condition_predictions = self._champions.predict(
            TargetGroup.CONDITION,
            snapshot.vector,
        )
        temperature = np.asarray(temperature_predictions.values, dtype=float).reshape(-1)
        if temperature.shape != (3,):
            raise ValueError("Temperature champion must return three targets")
        ordered_temperature = np.sort(temperature)
        wind = float(np.asarray(wind_predictions.values, dtype=float).reshape(-1)[0])
        wind = max(0.0, wind)
        if condition_predictions.probabilities is None:
            raise ValueError("Condition champion did not return probabilities")
        probabilities = np.asarray(condition_predictions.probabilities, dtype=float).reshape(-1)
        classes = condition_predictions.classes
        source = {label: float(probabilities[index]) for index, label in enumerate(classes)}
        aligned = np.asarray([source.get(label, 0.0) for label in CONDITION_LABELS], dtype=float)
        if aligned.sum() <= 0:
            raise ValueError("Condition champion returned invalid probabilities")
        aligned /= aligned.sum()
        label_index = int(np.argmax(aligned))
        label = WeatherClass(CONDITION_LABELS[label_index])
        forecast = Forecast(
            run_id=deterministic_forecast_run_id(
                location_id=location.id,
                cutoff_time=issue_time,
                valid_date=valid_date,
                idempotency_key=idempotency_key,
            ),
            location=location,
            issue_time=issue_time.astimezone(UTC),
            cutoff_time=issue_time.astimezone(UTC),
            valid_date=valid_date,
            temperature=TemperatureForecast(
                minimum=float(ordered_temperature[0]),
                mean=float(ordered_temperature[1]),
                maximum=float(ordered_temperature[2]),
            ),
            wind_gust_max_mps=wind,
            condition=ConditionForecast(
                label=label,
                confidence=float(aligned[label_index]),
                probabilities=tuple(
                    (WeatherClass(class_name), float(aligned[index]))
                    for index, class_name in enumerate(CONDITION_LABELS)
                ),
            ),
            models=(
                ("temperature", temperature_identity),
                ("wind-gust", wind_identity),
                ("condition", condition_identity),
            ),
            feature_contract_version=snapshot.vector.contract_version,
            feature_dataset_hash=snapshot.fingerprint,
        )
        return self._forecasts.save_complete(
            forecast,
            git_commit_sha=self._git_commit_sha,
        )
