from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy.orm import Session

from weather_platform.application.feature_snapshot import BuildFeatureSnapshotService
from weather_platform.application.forecasting import CreateForecastService
from weather_platform.application.live_ingestion import (
    LiveIngestionReport,
    LiveObservationIngestionService,
)
from weather_platform.application.refit import RefitAndRegisterService, RefitResult
from weather_platform.application.replay import (
    EvaluateOperationalReplayService,
    ReplayMode,
    ReplayReport,
)
from weather_platform.application.training import TrainingDataService
from weather_platform.config.settings import AppSettings
from weather_platform.domain.forecast import Forecast
from weather_platform.domain.weather import Location, WeatherInterval
from weather_platform.features.contract import FeatureContract
from weather_platform.infrastructure.database.bootstrap_repository import BootstrapRepository
from weather_platform.infrastructure.database.forecast_repository import (
    SqlAlchemyForecastRepository,
)
from weather_platform.infrastructure.database.model_decisions import (
    SqlAlchemyModelDecisionRepository,
)
from weather_platform.infrastructure.database.weather_repository import (
    SqlAlchemyDailyActualsRepository,
    SqlAlchemyDataQualityRepository,
    SqlAlchemyWeatherActualsRepository,
)
from weather_platform.infrastructure.mlflow import (
    MlflowModelRegistry,
    MlflowReplayTracker,
    MlflowSelectionTracker,
)
from weather_platform.infrastructure.mlflow.tracking import _git_commit
from weather_platform.infrastructure.object_storage import (
    S3FeatureSnapshotStorage,
    S3ImmutableObjectStorage,
)
from weather_platform.infrastructure.object_storage.curated import S3CuratedWeatherStorage
from weather_platform.infrastructure.weather_sources import OpenMeteoLiveSource
from weather_platform.infrastructure.weather_sources.open_meteo_contract import (
    OpenMeteoResponseNormalizer,
)
from weather_platform.modeling.training.selection import ModelSelectionService
from weather_platform.modeling.types import TargetGroup
from weather_platform.services import ChampionModelManager


def refresh_live_observations(
    *,
    session: Session,
    settings: AppSettings,
    cutoff_time: datetime,
) -> LiveIngestionReport:
    zone = ZoneInfo(settings.location.timezone)
    local_cutoff = cutoff_time.astimezone(zone)
    storage = S3ImmutableObjectStorage(settings.object_storage)
    return LiveObservationIngestionService(
        source=OpenMeteoLiveSource(settings.weather_sources),
        normalizer=OpenMeteoResponseNormalizer(),
        object_storage=storage,
        curated_storage=S3CuratedWeatherStorage(storage, bucket="weather-curated"),
        actuals_repository=SqlAlchemyWeatherActualsRepository(session),
        quality_repository=SqlAlchemyDataQualityRepository(session),
        raw_bucket="weather-raw",
    ).run(
        location=Location(
            id=settings.location.id,
            name=settings.location.name,
            latitude=settings.location.latitude,
            longitude=settings.location.longitude,
            timezone=settings.location.timezone,
        ),
        interval=WeatherInterval(
            local_cutoff.date() - timedelta(days=1),
            local_cutoff.date(),
        ),
        cutoff_time=cutoff_time,
    )


def train_and_register(
    *,
    session: Session,
    settings: AppSettings,
    target_group: TargetGroup,
    data_end: date,
    selection_run_id: str | None = None,
) -> RefitResult:
    prepared = TrainingDataService(
        hourly_reader=SqlAlchemyWeatherActualsRepository(session),
        daily_repository=SqlAlchemyDailyActualsRepository(session),
        settings=settings,
    ).prepare(
        target_group=target_group,
        data_end=data_end,
    )
    latest_bootstrap = BootstrapRepository(session).latest()
    bootstrap_run_id = str(latest_bootstrap.id) if latest_bootstrap else "manual"
    tracker = MlflowSelectionTracker(
        settings.mlflow,
        bootstrap_run_id=bootstrap_run_id,
    )
    selection = (
        tracker.load_selection(
            prepared.dataset,
            target_group=target_group,
            run_id=selection_run_id,
        )
        if selection_run_id is not None
        else ModelSelectionService(
            forecast_settings=settings.forecast,
            modeling_settings=settings.modeling,
            tracker=tracker,
        ).run(prepared.dataset, target_group=target_group)
    )
    return RefitAndRegisterService(
        registry=MlflowModelRegistry(settings.mlflow),
        decisions=SqlAlchemyModelDecisionRepository(session),
        modeling_settings=settings.modeling,
    ).run(
        selection=selection,
        full_dataset=prepared.dataset,
        bootstrap_run_id=bootstrap_run_id,
        critical_quality_passed=not SqlAlchemyDataQualityRepository(
            session
        ).has_critical_failures(),
    )


def create_forecast(
    *,
    session: Session,
    settings: AppSettings,
    issue_time: datetime,
    idempotency_key: str | None,
) -> Forecast:
    registry = MlflowModelRegistry(settings.mlflow)
    manager = ChampionModelManager(registry=registry, settings=settings)
    manager.reload()
    storage = S3ImmutableObjectStorage(settings.object_storage)
    service = CreateForecastService(
        features=BuildFeatureSnapshotService(
            hourly_reader=SqlAlchemyWeatherActualsRepository(session),
            storage=S3FeatureSnapshotStorage(storage, bucket="weather-features"),
            contract=FeatureContract.from_settings(settings.features),
        ),
        champions=manager,
        forecasts=SqlAlchemyForecastRepository(session),
        git_commit_sha=_git_commit(),
    )
    return service.run(
        location=Location(
            id=settings.location.id,
            name=settings.location.name,
            latitude=settings.location.latitude,
            longitude=settings.location.longitude,
            timezone=settings.location.timezone,
        ),
        issue_time=issue_time,
        idempotency_key=idempotency_key,
    )


def run_operational_replay(
    *,
    session: Session,
    settings: AppSettings,
    mode: ReplayMode,
    data_end: date,
    selection_run_ids: Mapping[TargetGroup, str] | None = None,
) -> tuple[ReplayReport, ...]:
    data_service = TrainingDataService(
        hourly_reader=SqlAlchemyWeatherActualsRepository(session),
        daily_repository=SqlAlchemyDailyActualsRepository(session),
        settings=settings,
    )
    evaluator = EvaluateOperationalReplayService(
        settings,
        tracker=MlflowReplayTracker(settings.mlflow),
    )
    reports: list[ReplayReport] = []
    for target_group in TargetGroup:
        prepared = data_service.prepare(target_group=target_group, data_end=data_end)
        selection_run_id = (
            selection_run_ids.get(target_group) if selection_run_ids is not None else None
        )
        tracker = MlflowSelectionTracker(settings.mlflow)
        selection = (
            tracker.load_selection(
                prepared.dataset,
                target_group=target_group,
                run_id=selection_run_id,
            )
            if selection_run_id is not None
            else ModelSelectionService(
                forecast_settings=settings.forecast,
                modeling_settings=settings.modeling,
                tracker=tracker,
            ).run(prepared.dataset, target_group=target_group)
        )
        reports.append(
            evaluator.run(
                prepared.dataset,
                selection=selection,
                mode=mode,
            )
        )
    return tuple(reports)
