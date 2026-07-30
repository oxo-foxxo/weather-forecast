from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx

from weather_platform.application.backfill import HistoricalBackfillService
from weather_platform.application.daily_targets import BuildDailyTargetsService
from weather_platform.application.data_validation import validate_persisted_interval
from weather_platform.application.evaluation import EvaluateForecastService
from weather_platform.application.external_benchmark import FetchExternalBenchmarkService
from weather_platform.application.live_ingestion import LiveObservationIngestionService
from weather_platform.application.recurring_training import TrainChallengerService
from weather_platform.application.replay import ReplayMode
from weather_platform.application.training import TrainingDataService
from weather_platform.cli.runtime import (
    create_forecast,
    run_operational_replay,
    train_and_register,
)
from weather_platform.config import AppSettings, load_settings
from weather_platform.domain.bootstrap import BootstrapPhase
from weather_platform.domain.temporal import last_complete_local_day
from weather_platform.domain.weather import WEATHER_CONTRACT_VERSION, Location, WeatherInterval
from weather_platform.infrastructure.database import create_session_factory
from weather_platform.infrastructure.database.benchmark_repository import (
    SqlAlchemyBenchmarkRepository,
)
from weather_platform.infrastructure.database.bootstrap_repository import (
    BootstrapRepository,
    configuration_fingerprint,
)
from weather_platform.infrastructure.database.evaluation_repository import (
    SqlAlchemyEvaluationRepository,
)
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
from weather_platform.infrastructure.mlflow import MlflowModelRegistry, MlflowSelectionTracker
from weather_platform.infrastructure.mlflow.tracking import _git_commit
from weather_platform.infrastructure.object_storage import (
    S3CuratedWeatherStorage,
    S3ImmutableObjectStorage,
)
from weather_platform.infrastructure.weather_sources import (
    OpenMeteoExternalForecastSource,
    OpenMeteoHistoricalSource,
    OpenMeteoLiveSource,
)
from weather_platform.infrastructure.weather_sources.open_meteo_contract import (
    OpenMeteoResponseNormalizer,
)
from weather_platform.modeling.training.selection import ModelSelectionService
from weather_platform.modeling.types import TargetGroup
from weather_platform.monitoring import METRICS

TaskResult = dict[str, str | int | bool]
INITIAL_BOOTSTRAP_STEPS = (
    "acquire_bootstrap_lock",
    "validate_environment",
    "resolve_date_boundaries",
    "inspect_checkpoints",
    "create_source_manifest",
    "download_historical_data",
    "persist_raw_responses",
    "normalize_hourly_data",
    "run_data_quality_checks",
    "calculate_daily_targets",
    "build_pre_holdout_features",
    "execute_expanding_window_model_selection",
    "execute_final_holdout_evaluation",
    "execute_operational_replay",
    "freeze_selected_configurations",
    "refit_on_all_eligible_data",
    "register_initial_model_versions",
    "execute_model_loading_tests",
    "assign_champion_aliases",
    "reload_api_models",
    "run_readiness_check",
    "persist_bootstrap_report",
    "release_lock",
)


def run_airflow_step(*, dag_id: str, step: str) -> TaskResult:
    settings = load_settings()
    if (
        dag_id == "weather_initial_bootstrap"
        and step
        not in {
            "acquire_bootstrap_lock",
            "reload_api_models",
            "release_lock",
        }
        and _checkpoint_exists(settings, step)
    ):
        return {"dag_id": dag_id, "step": step, "skipped": True}
    actions: dict[str, Callable[[AppSettings], TaskResult]] = {
        "acquire_bootstrap_lock": _acquire_bootstrap,
        "validate_environment": _validate_environment,
        "resolve_date_boundaries": _resolve_boundaries,
        "create_source_manifest": _create_source_manifest,
        "download_historical_data": _backfill,
        "fetch_chunks": _backfill,
        "run_data_quality_checks": _validate_data,
        "validate": _validate_data,
        "calculate_daily_targets": _build_targets,
        "build_daily_targets": _build_targets,
        "fetch_latest_actual_data": _ingest_live,
        "fetch_and_persist_external_forecast": _external_benchmark,
        "calculate_daily_actual_targets": _build_completed_target,
        "fetch_reference_actuals": _backfill_completed_day,
        "evaluate_own_model": _evaluate_completed_forecast,
        "execute_expanding_window_model_selection": _select_models,
        "execute_operational_replay": _operational_replay,
        "refit_on_all_eligible_data": _train_all,
        "train_candidate_models": _train_all,
        "verify_champion_readiness": _verify_champions,
        "load_champion_models": _verify_champions,
        "execute_model_loading_tests": _verify_champions,
        "atomically_persist_complete_forecast": _forecast,
        "reload_api_models": _reload_api,
        "reload_serving": _reload_api,
        "run_readiness_check": _readiness,
        "persist_bootstrap_report": _persist_bootstrap_report,
        "release_lock": _complete_bootstrap,
    }
    action = actions.get(step, _checkpoint)
    try:
        result = action(settings)
        _record_step(dag_id=dag_id, step=step)
        return {"dag_id": dag_id, "step": step, **result}
    except Exception as exc:
        METRICS.pipeline_failures.labels(dag_id, step).inc()
        if dag_id == "weather_initial_bootstrap":
            _mark_failed(step=step, error=str(exc))
        raise


def _acquire_bootstrap(settings: AppSettings) -> TaskResult:
    redacted = settings.model_dump_json(
        exclude={
            "database": {"password"},
            "object_storage": {"secret_key"},
            "api": {"internal_service_token"},
        }
    )
    with create_session_factory(settings.database)() as session:
        run = BootstrapRepository(session).start_or_resume(
            configuration_hash=configuration_fingerprint(redacted),
            git_commit_sha=_git_commit(),
        )
    return {"bootstrap_run_id": str(run.id)}


def _validate_environment(settings: AppSettings) -> TaskResult:
    return {"environment": settings.environment, "configuration": "valid"}


def _resolve_boundaries(settings: AppSettings) -> TaskResult:
    today = datetime.now(ZoneInfo(settings.location.timezone)).date()
    data_end = last_complete_local_day(today, timezone=settings.location.timezone)
    with create_session_factory(settings.database)() as session:
        BootstrapRepository(session).record_boundaries(
            history_start=settings.forecast.history_start,
            data_end=data_end,
        )
    return {
        "history_start": settings.forecast.history_start.isoformat(),
        "data_end": data_end.isoformat(),
    }


def _create_source_manifest(settings: AppSettings) -> TaskResult:
    start, end = _default_interval(settings)
    with create_session_factory(settings.database)() as session:
        run = BootstrapRepository(session).latest()
        if run is None:
            raise RuntimeError("Bootstrap run is absent")
        run_id = str(run.id)
    payload = json.dumps(
        {
            "bootstrap_run_id": run_id,
            "provider": "open_meteo",
            "dataset": "historical_hourly",
            "provider_model": settings.weather_sources.historical_model,
            "location_id": settings.location.id,
            "history_start": start.isoformat(),
            "data_end": end.isoformat(),
            "weather_contract_version": WEATHER_CONTRACT_VERSION,
            "feature_contract_version": settings.features.contract_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    reference = S3ImmutableObjectStorage(settings.object_storage).put_if_absent(
        bucket="weather-reports",
        key=f"bootstrap/{run_id}/source-manifest.json",
        payload=payload,
        content_type="application/json",
        metadata={"bootstrap-run-id": run_id, "artifact-kind": "source-manifest"},
    )
    return {"source_manifest_uri": reference.uri}


def _backfill(settings: AppSettings) -> TaskResult:
    start, end = _default_interval(settings)
    return _backfill_interval(settings, start=start, end=end)


def _backfill_interval(
    settings: AppSettings,
    *,
    start: date,
    end: date,
) -> TaskResult:
    location = _location(settings)
    with create_session_factory(settings.database)() as session:
        storage = S3ImmutableObjectStorage(settings.object_storage)
        report = HistoricalBackfillService(
            source=OpenMeteoHistoricalSource(settings.weather_sources),
            normalizer=OpenMeteoResponseNormalizer(),
            object_storage=storage,
            curated_storage=S3CuratedWeatherStorage(storage, bucket="weather-curated"),
            actuals_repository=SqlAlchemyWeatherActualsRepository(session),
            quality_repository=SqlAlchemyDataQualityRepository(session),
            raw_bucket="weather-raw",
            chunk_days=settings.weather_sources.historical_chunk_days,
            model=settings.weather_sources.historical_model,
        ).run(location=location, start_date=start, end_date=end)
    return {"rows_received": report.rows_received, "rows_inserted": report.rows_inserted}


def _validate_data(settings: AppSettings) -> TaskResult:
    start, end = _default_interval(settings)
    with create_session_factory(settings.database)() as session:
        report = validate_persisted_interval(
            SqlAlchemyWeatherActualsRepository(session),
            location_id=settings.location.id,
            provider="open_meteo",
            interval=WeatherInterval(start, end),
        )
    if not report.complete:
        raise RuntimeError("Historical interval is incomplete")
    return {"observed_hours": report.observed_hours, "complete": report.complete}


def _build_targets(settings: AppSettings) -> TaskResult:
    start, end = _default_interval(settings)
    with create_session_factory(settings.database)() as session:
        report = BuildDailyTargetsService(
            hourly_reader=SqlAlchemyWeatherActualsRepository(session),
            daily_repository=SqlAlchemyDailyActualsRepository(session),
        ).run(
            location_id=settings.location.id,
            timezone=settings.location.timezone,
            provider="open_meteo",
            interval=WeatherInterval(start, end),
        )
    return {"rows_persisted": report.rows_persisted}


def _ingest_live(settings: AppSettings) -> TaskResult:
    zone = ZoneInfo(settings.location.timezone)
    cutoff = datetime.now(zone)
    interval = WeatherInterval(
        cutoff.date() - timedelta(days=1),
        cutoff.date(),
    )
    with create_session_factory(settings.database)() as session:
        storage = S3ImmutableObjectStorage(settings.object_storage)
        report = LiveObservationIngestionService(
            source=OpenMeteoLiveSource(settings.weather_sources),
            normalizer=OpenMeteoResponseNormalizer(),
            object_storage=storage,
            curated_storage=S3CuratedWeatherStorage(storage, bucket="weather-curated"),
            actuals_repository=SqlAlchemyWeatherActualsRepository(session),
            quality_repository=SqlAlchemyDataQualityRepository(session),
            raw_bucket="weather-raw",
        ).run(
            location=_location(settings),
            interval=interval,
            cutoff_time=cutoff,
        )
    return {
        "eligible_rows": report.eligible_rows,
        "rows_inserted": report.rows_inserted,
    }


def _backfill_completed_day(settings: AppSettings) -> TaskResult:
    zone = ZoneInfo(settings.location.timezone)
    completed = datetime.now(zone).date() - timedelta(days=1)
    return _backfill_interval(settings, start=completed, end=completed)


def _external_benchmark(settings: AppSettings) -> TaskResult:
    zone = ZoneInfo(settings.location.timezone)
    now = datetime.now(zone)
    issue_time = now.replace(
        hour=settings.forecast.issue_hour,
        minute=settings.forecast.issue_minute,
        second=0,
        microsecond=0,
    )
    valid_date = issue_time.date() + timedelta(days=1)
    with create_session_factory(settings.database)() as session:
        storage = S3ImmutableObjectStorage(settings.object_storage)
        result = FetchExternalBenchmarkService(
            source=OpenMeteoExternalForecastSource(settings.weather_sources),
            normalizer=OpenMeteoResponseNormalizer(),
            object_storage=storage,
            repository=SqlAlchemyBenchmarkRepository(session),
            raw_bucket="weather-raw",
        ).run(
            location=_location(settings),
            issue_time=issue_time,
            valid_date=valid_date,
        )
    return {
        "valid_date": result.valid_date.isoformat(),
        "benchmark_rows_inserted": result.rows_inserted,
    }


def _build_completed_target(settings: AppSettings) -> TaskResult:
    zone = ZoneInfo(settings.location.timezone)
    completed = datetime.now(zone).date() - timedelta(days=1)
    with create_session_factory(settings.database)() as session:
        report = BuildDailyTargetsService(
            hourly_reader=SqlAlchemyWeatherActualsRepository(session),
            daily_repository=SqlAlchemyDailyActualsRepository(session),
        ).run(
            location_id=settings.location.id,
            timezone=settings.location.timezone,
            provider="open_meteo",
            interval=WeatherInterval(completed, completed),
        )
    return {"rows_persisted": report.rows_persisted}


def _evaluate_completed_forecast(settings: AppSettings) -> TaskResult:
    zone = ZoneInfo(settings.location.timezone)
    completed = datetime.now(zone).date() - timedelta(days=1)
    with create_session_factory(settings.database)() as session:
        rows = EvaluateForecastService(
            forecasts=SqlAlchemyForecastRepository(session),
            actuals=SqlAlchemyDailyActualsRepository(session),
            evaluations=SqlAlchemyEvaluationRepository(session),
        ).run(
            location_id=settings.location.id,
            provider="open_meteo",
            valid_date=completed,
        )
    return {"evaluation_rows": len(rows), "valid_date": completed.isoformat()}


def _select_models(settings: AppSettings) -> TaskResult:
    _, data_end = _default_interval(settings)
    run_ids: dict[str, str] = {}
    with create_session_factory(settings.database)() as session:
        bootstrap = BootstrapRepository(session).latest()
        bootstrap_run_id = str(bootstrap.id) if bootstrap else "manual"
        data_service = TrainingDataService(
            hourly_reader=SqlAlchemyWeatherActualsRepository(session),
            daily_repository=SqlAlchemyDailyActualsRepository(session),
            settings=settings,
        )
        for target_group in TargetGroup:
            prepared = data_service.prepare(
                target_group=target_group,
                data_end=data_end,
            )
            selection = ModelSelectionService(
                forecast_settings=settings.forecast,
                modeling_settings=settings.modeling,
                tracker=MlflowSelectionTracker(
                    settings.mlflow,
                    bootstrap_run_id=bootstrap_run_id,
                ),
            ).run(prepared.dataset, target_group=target_group)
            if selection.selection_run_id is None:
                raise RuntimeError(f"Selection run was not tracked for {target_group.value}")
            run_ids[target_group.value] = selection.selection_run_id
        BootstrapRepository(session).record_checkpoint(
            step="execute_expanding_window_model_selection",
            fingerprints={
                f"selection_run_id_{target}": run_id for target, run_id in run_ids.items()
            },
        )
    return {"selection_run_ids": json.dumps(run_ids, sort_keys=True)}


def _operational_replay(settings: AppSettings) -> TaskResult:
    _, data_end = _default_interval(settings)
    mode = ReplayMode(settings.forecast.replay_mode)
    selection_run_ids = _resolved_selection_run_ids(settings)
    with create_session_factory(settings.database)() as session:
        reports = run_operational_replay(
            session=session,
            settings=settings,
            mode=mode,
            data_end=data_end,
            selection_run_ids=selection_run_ids,
        )
    return {
        "replay_mode": mode.value,
        "replay_run_ids": json.dumps(
            {report.target_group.value: report.run_id or "untracked" for report in reports},
            sort_keys=True,
        ),
    }


def _train_all(settings: AppSettings) -> TaskResult:
    _, end = _default_interval(settings)
    versions: dict[str, str] = {}
    selection_run_ids = _resolved_selection_run_ids(settings)
    with create_session_factory(settings.database)() as session:
        registry = MlflowModelRegistry(settings.mlflow)
        for target_group in TargetGroup:
            champion = registry.resolve_alias(
                model_name=target_group.registered_model_name,
                alias="champion",
            )
            if champion is not None:
                prepared = TrainingDataService(
                    hourly_reader=SqlAlchemyWeatherActualsRepository(session),
                    daily_repository=SqlAlchemyDailyActualsRepository(session),
                    settings=settings,
                ).prepare(target_group=target_group, data_end=end)
                latest = BootstrapRepository(session).latest()
                challenger = TrainChallengerService(
                    settings=settings,
                    registry=registry,
                    decisions=SqlAlchemyModelDecisionRepository(session),
                    tracker=MlflowSelectionTracker(settings.mlflow),
                ).run(
                    dataset=prepared.dataset,
                    target_group=target_group,
                    bootstrap_run_id=str(latest.id) if latest else "weekly",
                    data_quality_passed=not SqlAlchemyDataQualityRepository(
                        session
                    ).has_critical_failures(),
                )
                versions[target_group.value] = challenger.artifact.version
                METRICS.model_promotions.labels(
                    target_group.value,
                    str(challenger.decision.decision_type),
                ).inc()
                continue
            result = train_and_register(
                session=session,
                settings=settings,
                target_group=target_group,
                data_end=end,
                selection_run_id=selection_run_ids[target_group],
            )
            if not result.decision.approved:
                raise RuntimeError(
                    f"Initial champion rejected for {target_group.value}: {result.decision.reason}"
                )
            versions[target_group.value] = result.artifact.version
    return {"registered_versions": json.dumps(versions, sort_keys=True)}


def _resolved_selection_run_ids(settings: AppSettings) -> dict[TargetGroup, str]:
    with create_session_factory(settings.database)() as session:
        repository = BootstrapRepository(session)
        run = repository.latest()
        if run is None:
            raise RuntimeError("Bootstrap run is absent")
        resolved: dict[TargetGroup, str] = {}
        tracker = MlflowSelectionTracker(
            settings.mlflow,
            bootstrap_run_id=str(run.id),
        )
        for target_group in TargetGroup:
            key = f"selection_run_id_{target_group.value}"
            run_id = run.dataset_fingerprints.get(key)
            resolved[target_group] = run_id or tracker.latest_selection_run_id(target_group)
        repository.record_checkpoint(
            step="execute_expanding_window_model_selection",
            fingerprints={
                f"selection_run_id_{target.value}": run_id for target, run_id in resolved.items()
            },
        )
    return resolved


def _verify_champions(settings: AppSettings) -> TaskResult:
    registry = MlflowModelRegistry(settings.mlflow)
    missing = [
        target.value
        for target in TargetGroup
        if registry.resolve_alias(
            model_name=target.registered_model_name,
            alias="champion",
        )
        is None
    ]
    if missing:
        raise RuntimeError(f"Champion aliases are absent: {missing}")
    return {"champions_ready": True}


def _forecast(settings: AppSettings) -> TaskResult:
    zone = ZoneInfo(settings.location.timezone)
    now = datetime.now(zone)
    issue_time = now.replace(
        hour=settings.forecast.issue_hour,
        minute=settings.forecast.issue_minute,
        second=0,
        microsecond=0,
    )
    with create_session_factory(settings.database)() as session:
        result = create_forecast(
            session=session,
            settings=settings,
            issue_time=issue_time,
            idempotency_key=f"airflow-{issue_time.date().isoformat()}",
        )
    METRICS.forecast_created_timestamp.set(result.issue_time.timestamp())
    METRICS.forecast_missing_targets.set(0)
    return {"forecast_run_id": str(result.run_id), "valid_date": result.valid_date.isoformat()}


def _reload_api(settings: AppSettings) -> TaskResult:
    response = httpx.post(
        "http://weather-api:8000/internal/models/reload",
        headers={"X-Service-Token": settings.api.internal_service_token.get_secret_value()},
        timeout=30,
    )
    response.raise_for_status()
    return {"reloaded": True}


def _readiness(settings: AppSettings) -> TaskResult:
    del settings
    response = httpx.get("http://weather-api:8000/v1/models/champions", timeout=10)
    response.raise_for_status()
    champions = response.json()
    expected_targets = {target_group.value for target_group in TargetGroup}
    loaded_targets = {
        champion["target_group"]
        for champion in champions
        if champion.get("loaded") and champion.get("version")
    }
    if loaded_targets != expected_targets:
        raise RuntimeError("Weather API is not ready")
    return {"ready": True}


def _persist_bootstrap_report(settings: AppSettings) -> TaskResult:
    with create_session_factory(settings.database)() as session:
        run = BootstrapRepository(session).latest()
        if run is None:
            raise RuntimeError("Bootstrap run is absent")
        run_id = str(run.id)
        report: dict[str, object] = {
            "bootstrap_run_id": run_id,
            "status": run.status,
            "phase": str(run.phase),
            "history_start": run.history_start.isoformat() if run.history_start else None,
            "data_end": run.data_end.isoformat() if run.data_end else None,
            "configuration_hash": run.configuration_hash,
            "git_commit_sha": run.git_commit_sha,
            "completed_checkpoints": list(run.completed_checkpoints),
            "dataset_fingerprints": dict(run.dataset_fingerprints),
            "created_at": run.started_at.astimezone(UTC).isoformat(),
        }
    registry = MlflowModelRegistry(settings.mlflow)
    champions = {
        target.value: {
            "registered_model": artifact.registered_model,
            "version": artifact.version,
            "run_id": artifact.run_id,
        }
        for target in TargetGroup
        if (
            artifact := registry.resolve_alias(
                model_name=target.registered_model_name,
                alias="champion",
            )
        )
        is not None
    }
    report["champions"] = champions
    payload = json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    reference = S3ImmutableObjectStorage(settings.object_storage).put_if_absent(
        bucket="weather-reports",
        key=f"bootstrap/{run_id}/report.json",
        payload=payload,
        content_type="application/json",
        metadata={"bootstrap-run-id": run_id, "artifact-kind": "bootstrap-report"},
    )
    return {"bootstrap_report_uri": reference.uri}


def _complete_bootstrap(settings: AppSettings) -> TaskResult:
    with create_session_factory(settings.database)() as session:
        run = BootstrapRepository(session).complete()
    return {"bootstrap_run_id": str(run.id), "status": run.status}


def _checkpoint(settings: AppSettings) -> TaskResult:
    del settings
    return {"checkpoint": True}


def _record_step(*, dag_id: str, step: str) -> None:
    if dag_id != "weather_initial_bootstrap" or step in {
        "acquire_bootstrap_lock",
        "release_lock",
    }:
        return
    settings = load_settings()
    if _checkpoint_exists(settings, step):
        return
    phase_by_step = {
        "download_historical_data": BootstrapPhase.HISTORY_INGESTED,
        "run_data_quality_checks": BootstrapPhase.DATA_VALIDATED,
        "build_pre_holdout_features": BootstrapPhase.FEATURES_BUILT,
        "execute_final_holdout_evaluation": BootstrapPhase.MODELS_EVALUATED,
        "register_initial_model_versions": BootstrapPhase.MODELS_REGISTERED,
        "run_readiness_check": BootstrapPhase.SERVING_READY,
    }
    with create_session_factory(settings.database)() as session:
        BootstrapRepository(session).record_checkpoint(
            step=step,
            phase=phase_by_step.get(step),
        )
    phase = phase_by_step.get(step)
    if phase is not None:
        METRICS.bootstrap_phase.set(list(BootstrapPhase).index(phase))
        METRICS.bootstrap_phase_transition_timestamp.set(datetime.now().timestamp())


def _mark_failed(*, step: str, error: str) -> None:
    settings = load_settings()
    with create_session_factory(settings.database)() as session:
        BootstrapRepository(session).fail(step=step, error=error)


def _checkpoint_exists(settings: AppSettings, step: str) -> bool:
    with create_session_factory(settings.database)() as session:
        latest = BootstrapRepository(session).latest()
        return latest is not None and step in latest.completed_checkpoints


def _default_interval(settings: AppSettings) -> tuple[date, date]:
    today = datetime.now(ZoneInfo(settings.location.timezone)).date()
    return (
        settings.forecast.history_start,
        last_complete_local_day(today, timezone=settings.location.timezone),
    )


def _location(settings: AppSettings) -> Location:
    return Location(
        id=settings.location.id,
        name=settings.location.name,
        latitude=settings.location.latitude,
        longitude=settings.location.longitude,
        timezone=settings.location.timezone,
    )
