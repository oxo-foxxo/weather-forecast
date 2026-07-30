from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from math import ceil
from zoneinfo import ZoneInfo

from weather_platform.application.ports.weather_repository import (
    DailyActualsRepository,
    HourlyWeatherReader,
)
from weather_platform.config.settings import AppSettings
from weather_platform.domain.weather import WEATHER_CONTRACT_VERSION, Location
from weather_platform.features.builder import PointInTimeFeatureBuilder
from weather_platform.features.contract import FeatureContract
from weather_platform.features.training import build_training_examples
from weather_platform.modeling.dataset import SupervisedDataset, build_supervised_dataset
from weather_platform.modeling.training.selection import (
    ModelSelectionService,
    SelectionResult,
    SelectionTracker,
)
from weather_platform.modeling.types import TargetGroup


@dataclass(frozen=True, slots=True)
class PreparedTrainingData:
    dataset: SupervisedDataset
    first_issue_date: date
    last_issue_date: date


class TrainingDataService:
    def __init__(
        self,
        *,
        hourly_reader: HourlyWeatherReader,
        daily_repository: DailyActualsRepository,
        settings: AppSettings,
    ) -> None:
        self._hourly_reader = hourly_reader
        self._daily_repository = daily_repository
        self._settings = settings

    def prepare(
        self,
        *,
        target_group: TargetGroup,
        data_end: date,
        provider: str = "open_meteo",
    ) -> PreparedTrainingData:
        location_settings = self._settings.location
        location = Location(
            id=location_settings.id,
            name=location_settings.name,
            latitude=location_settings.latitude,
            longitude=location_settings.longitude,
            timezone=location_settings.timezone,
        )
        minimum_days = ceil(self._settings.features.minimum_history_hours / 24)
        first_issue_date = self._settings.forecast.history_start + timedelta(days=minimum_days)
        last_issue_date = data_end - timedelta(days=1)
        if first_issue_date > last_issue_date:
            raise ValueError("Insufficient history to prepare the training dataset")
        zone = ZoneInfo(location.timezone)
        hourly_start = datetime.combine(
            self._settings.forecast.history_start,
            time.min,
            tzinfo=zone,
        ).astimezone(UTC)
        last_cutoff = datetime.combine(
            last_issue_date,
            time(
                self._settings.forecast.issue_hour,
                self._settings.forecast.issue_minute,
            ),
            tzinfo=zone,
        ).astimezone(UTC)
        hourly = self._hourly_reader.load_hourly(
            location_id=location.id,
            provider=provider,
            contract_version=WEATHER_CONTRACT_VERSION,
            start=hourly_start,
            end_exclusive=last_cutoff + timedelta(microseconds=1),
        )
        daily = self._daily_repository.load_daily(
            location_id=location.id,
            provider=provider,
            start_date=first_issue_date + timedelta(days=1),
            end_date=data_end,
        )
        examples = build_training_examples(
            PointInTimeFeatureBuilder(FeatureContract.from_settings(self._settings.features)),
            hourly_rows=hourly,
            daily_actuals=daily,
            location=location,
            first_issue_date=first_issue_date,
            last_issue_date=last_issue_date,
            issue_hour=self._settings.forecast.issue_hour,
            issue_minute=self._settings.forecast.issue_minute,
        )
        return PreparedTrainingData(
            dataset=build_supervised_dataset(examples, target_group=target_group),
            first_issue_date=first_issue_date,
            last_issue_date=last_issue_date,
        )


class TrainTargetService:
    def __init__(
        self,
        *,
        data_service: TrainingDataService,
        settings: AppSettings,
        tracker: SelectionTracker | None = None,
    ) -> None:
        self._data_service = data_service
        self._selection = ModelSelectionService(
            forecast_settings=settings.forecast,
            modeling_settings=settings.modeling,
            tracker=tracker,
        )

    def run(self, *, target_group: TargetGroup, data_end: date) -> SelectionResult:
        prepared = self._data_service.prepare(
            target_group=target_group,
            data_end=data_end,
        )
        return self._selection.run(prepared.dataset, target_group=target_group)
