from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

import boto3
import httpx
import typer
from rich.console import Console
from rich.table import Table
from sqlalchemy import text

from weather_platform.api.schemas import ForecastResponse
from weather_platform.application.backfill import HistoricalBackfillService
from weather_platform.application.benchmark import ImportAnalystForecastsService
from weather_platform.application.daily_targets import BuildDailyTargetsService
from weather_platform.application.data_validation import validate_persisted_interval
from weather_platform.application.evaluation import EvaluateForecastService
from weather_platform.application.feature_snapshot import BuildFeatureSnapshotService
from weather_platform.application.forecast_comparison import (
    compare_forecast_with_actuals,
)
from weather_platform.application.infrastructure_bootstrap import mark_infrastructure_ready
from weather_platform.application.model_lifecycle import (
    ManualPromoteService,
    RollbackRequest,
    RollbackService,
)
from weather_platform.application.model_performance import ChampionPerformance
from weather_platform.application.replay import ReplayMode
from weather_platform.application.system_status import get_system_status
from weather_platform.cli.runtime import create_forecast as run_create_forecast
from weather_platform.cli.runtime import (
    refresh_live_observations,
    run_operational_replay,
    train_and_register,
)
from weather_platform.config import load_settings
from weather_platform.domain.temporal import last_complete_local_day
from weather_platform.domain.weather import Location, WeatherInterval
from weather_platform.entrypoints.airflow_tasks import (
    INITIAL_BOOTSTRAP_STEPS,
    run_airflow_step,
)
from weather_platform.features.contract import FeatureContract
from weather_platform.infrastructure.database import create_session_factory
from weather_platform.infrastructure.database.benchmark_repository import (
    SqlAlchemyBenchmarkRepository,
)
from weather_platform.infrastructure.database.bootstrap_repository import BootstrapRepository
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
from weather_platform.infrastructure.mlflow import (
    MlflowModelRegistry,
    MlflowPerformanceReader,
)
from weather_platform.infrastructure.object_storage import (
    S3CuratedWeatherStorage,
    S3FeatureSnapshotStorage,
    S3ImmutableObjectStorage,
)
from weather_platform.infrastructure.weather_sources import OpenMeteoHistoricalSource
from weather_platform.infrastructure.weather_sources.analyst_csv import AnalystCsvForecastSource
from weather_platform.infrastructure.weather_sources.open_meteo_contract import (
    OpenMeteoResponseNormalizer,
)
from weather_platform.modeling.types import TargetGroup
from weather_platform.services import ChampionModelManager
from weather_platform.services.model_fixture import deterministic_model_input

app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)
stack_app = typer.Typer(no_args_is_help=True)
bootstrap_app = typer.Typer(no_args_is_help=True)
data_app = typer.Typer(no_args_is_help=True)
features_app = typer.Typer(no_args_is_help=True)
train_app = typer.Typer(no_args_is_help=True)
replay_app = typer.Typer(no_args_is_help=True)
forecast_app = typer.Typer(no_args_is_help=True)
models_app = typer.Typer(no_args_is_help=True)
benchmark_app = typer.Typer(no_args_is_help=True)
app.add_typer(stack_app, name="stack")
app.add_typer(bootstrap_app, name="bootstrap")
app.add_typer(data_app, name="data")
app.add_typer(features_app, name="features")
app.add_typer(train_app, name="train")
app.add_typer(replay_app, name="replay")
app.add_typer(forecast_app, name="forecast")
app.add_typer(models_app, name="models")
app.add_typer(benchmark_app, name="benchmark")
console = Console()


def _emit(payload: Mapping[str, object], as_json: bool) -> None:
    if as_json:
        console.print_json(json.dumps(payload, default=str))
        return
    for key, value in payload.items():
        console.print(f"{key}: {value}")


def _performance_payload(performance: ChampionPerformance) -> dict[str, object]:
    return {
        "target_group": performance.target_group.value,
        "registered_model": performance.registered_model,
        "version": performance.version,
        "family": performance.family,
        "refit_run_id": performance.refit_run_id,
        "selection_run_id": performance.selection_run_id,
        "holdout_start": performance.holdout_start,
        "holdout_end": performance.holdout_end,
        "primary_metric": performance.primary.name,
        "higher_is_better": performance.primary.higher_is_better,
        "model_value": performance.primary.model_value,
        "naive_baseline_value": performance.primary.baseline_value,
        "absolute_change": performance.primary.absolute_change,
        "relative_improvement_percent": (performance.primary.relative_improvement_percent),
        "holdout_metrics": performance.holdout_metrics,
        "naive_holdout_metrics": performance.baseline_metrics,
    }


def _render_performance_table(
    performances: tuple[ChampionPerformance, ...],
) -> None:
    table = Table(title="Champion model holdout performance")
    table.add_column("Model", no_wrap=True)
    table.add_column("Ver.", justify="right")
    table.add_column("Primary metric", no_wrap=True)
    table.add_column("Champion", justify="right")
    table.add_column("Naive", justify="right")
    table.add_column("Improvement", justify="right")
    for performance in performances:
        table.add_row(
            performance.target_group.value,
            performance.version,
            performance.primary.name,
            f"{performance.primary.model_value:.4f}",
            f"{performance.primary.baseline_value:.4f}",
            f"{performance.primary.relative_improvement_percent:+.2f}%",
        )
    console.print(table)
    console.print(
        "Temperature and wind metrics are errors (lower is better); "
        "condition balanced accuracy is higher-is-better."
    )
    for performance in performances:
        console.print(
            f"{performance.target_group.value}: family={performance.family}, "
            f"holdout={performance.holdout_start}..{performance.holdout_end}"
        )


def _render_metric_details(performance: ChampionPerformance) -> None:
    table = Table(title=f"{performance.target_group.value} holdout metrics")
    table.add_column("Metric")
    table.add_column("Champion", justify="right")
    table.add_column("Naive", justify="right")
    table.add_column("Change", justify="right")
    for metric in sorted(performance.holdout_metrics):
        champion = performance.holdout_metrics[metric]
        baseline = performance.baseline_metrics.get(metric)
        table.add_row(
            metric,
            f"{champion:.4f}",
            f"{baseline:.4f}" if baseline is not None else "n/a",
            f"{champion - baseline:+.4f}" if baseline is not None else "n/a",
        )
    console.print(table)
    console.print(f"selection_run_id: {performance.selection_run_id}")
    console.print(f"refit_run_id: {performance.refit_run_id}")


@stack_app.command("doctor")
def doctor(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    settings = load_settings()
    checks: dict[str, str] = {}
    failures = 0
    try:
        with create_session_factory(settings.database)() as session:
            session.execute(text("SELECT 1"))
        checks["postgresql"] = "ok"
    except Exception as exc:
        checks["postgresql"] = f"failed: {type(exc).__name__}"
        failures += 1
    try:
        client = boto3.client(
            "s3",
            endpoint_url=settings.object_storage.endpoint_url,
            aws_access_key_id=settings.object_storage.access_key,
            aws_secret_access_key=settings.object_storage.secret_key.get_secret_value(),
        )
        client.list_buckets()
        checks["minio"] = "ok"
    except Exception as exc:
        checks["minio"] = f"failed: {type(exc).__name__}"
        failures += 1
    for name, url in (
        ("mlflow", f"{settings.mlflow.tracking_uri}/health"),
        ("airflow", f"{settings.airflow.base_url}/api/v2/monitor/health"),
    ):
        try:
            response = httpx.get(url, timeout=5)
            response.raise_for_status()
            checks[name] = "ok"
        except Exception as exc:
            checks[name] = f"failed: {type(exc).__name__}"
            failures += 1
    _emit({"status": "healthy" if failures == 0 else "unhealthy", "checks": checks}, as_json)
    if failures:
        raise typer.Exit(code=1)


@bootstrap_app.command("status")
def bootstrap_status(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    settings = load_settings()
    with create_session_factory(settings.database)() as session:
        system = get_system_status(session)
    _emit(
        {
            "phase": system.phase,
            "ready": system.ready,
            "detail": system.detail,
        },
        as_json,
    )


@bootstrap_app.command("mark-infrastructure-ready", hidden=True)
def bootstrap_mark_infrastructure_ready(
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    settings = load_settings()
    with create_session_factory(settings.database)() as session:
        result = mark_infrastructure_ready(session, settings)
    _emit({"bootstrap_run_id": result.run_id, "phase": result.phase}, as_json)


def _run_bootstrap(*, as_json: bool) -> None:
    for step in INITIAL_BOOTSTRAP_STEPS:
        result = run_airflow_step(dag_id="weather_initial_bootstrap", step=step)
        _emit(result, as_json)


@bootstrap_app.command("run")
def bootstrap_run(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    _run_bootstrap(as_json=as_json)


@bootstrap_app.command("resume")
def bootstrap_resume(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    _run_bootstrap(as_json=as_json)


@bootstrap_app.command("reset")
def bootstrap_reset(
    confirm: Annotated[bool, typer.Option("--confirm")] = False,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    if not confirm:
        console.print("Use --confirm to reset bootstrap state", style="red")
        raise typer.Exit(code=2)
    settings = load_settings()
    with create_session_factory(settings.database)() as session:
        deleted = BootstrapRepository(session).reset_state()
    _emit({"deleted_bootstrap_runs": deleted}, as_json)


@data_app.command("backfill")
def data_backfill(
    start: Annotated[
        datetime | None,
        typer.Option("--start", formats=["%Y-%m-%d"], help="First local date"),
    ] = None,
    end: Annotated[
        datetime | None,
        typer.Option("--end", formats=["%Y-%m-%d"], help="Last complete local date"),
    ] = None,
    force_recompute: Annotated[
        bool,
        typer.Option("--force-recompute", help="Fetch complete chunks again"),
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    settings = load_settings()
    today = datetime.now(ZoneInfo(settings.location.timezone)).date()
    resolved_start = start.date() if start is not None else settings.forecast.history_start
    resolved_end = (
        end.date()
        if end is not None
        else last_complete_local_day(today, timezone=settings.location.timezone)
    )
    latest_allowed = last_complete_local_day(
        today,
        timezone=settings.location.timezone,
    )
    if resolved_end > latest_allowed:
        raise typer.BadParameter(
            f"End date must not exceed the last complete local day: {latest_allowed}"
        )
    location = Location(
        id=settings.location.id,
        name=settings.location.name,
        latitude=settings.location.latitude,
        longitude=settings.location.longitude,
        timezone=settings.location.timezone,
    )
    with create_session_factory(settings.database)() as session:
        object_storage = S3ImmutableObjectStorage(settings.object_storage)
        service = HistoricalBackfillService(
            source=OpenMeteoHistoricalSource(settings.weather_sources),
            normalizer=OpenMeteoResponseNormalizer(),
            object_storage=object_storage,
            curated_storage=S3CuratedWeatherStorage(
                object_storage,
                bucket="weather-curated",
            ),
            actuals_repository=SqlAlchemyWeatherActualsRepository(session),
            quality_repository=SqlAlchemyDataQualityRepository(session),
            raw_bucket="weather-raw",
            chunk_days=settings.weather_sources.historical_chunk_days,
            model=settings.weather_sources.historical_model,
        )
        report = service.run(
            location=location,
            start_date=resolved_start,
            end_date=resolved_end,
            force_recompute=force_recompute,
        )
    _emit(
        {
            "start_date": report.start_date,
            "end_date": report.end_date,
            "chunks_total": report.chunks_total,
            "chunks_skipped": report.chunks_skipped,
            "rows_received": report.rows_received,
            "rows_inserted": report.rows_inserted,
            "raw_objects": len(report.raw_uris),
            "curated_objects": len(report.curated_uris),
            "dataset_fingerprints": report.dataset_fingerprints,
        },
        as_json,
    )


@data_app.command("validate")
def data_validate(
    start: Annotated[
        datetime | None,
        typer.Option("--start", formats=["%Y-%m-%d"], help="First local date"),
    ] = None,
    end: Annotated[
        datetime | None,
        typer.Option("--end", formats=["%Y-%m-%d"], help="Last local date"),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    settings = load_settings()
    today = datetime.now(ZoneInfo(settings.location.timezone)).date()
    interval = WeatherInterval(
        start.date() if start is not None else settings.forecast.history_start,
        end.date()
        if end is not None
        else last_complete_local_day(today, timezone=settings.location.timezone),
    )
    with create_session_factory(settings.database)() as session:
        report = validate_persisted_interval(
            SqlAlchemyWeatherActualsRepository(session),
            location_id=settings.location.id,
            provider="open_meteo",
            interval=interval,
        )
    _emit(
        {
            "start_date": interval.start_date,
            "end_date": interval.end_date,
            "observed_hours": report.observed_hours,
            "expected_hours": report.expected_hours,
            "complete": report.complete,
            "contract_version": report.contract_version,
        },
        as_json,
    )
    if not report.complete:
        raise typer.Exit(code=1)


@data_app.command("build-targets")
def data_build_targets(
    start: Annotated[
        datetime | None,
        typer.Option("--start", formats=["%Y-%m-%d"], help="First valid date"),
    ] = None,
    end: Annotated[
        datetime | None,
        typer.Option("--end", formats=["%Y-%m-%d"], help="Last valid date"),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    settings = load_settings()
    today = datetime.now(ZoneInfo(settings.location.timezone)).date()
    interval = WeatherInterval(
        start.date() if start is not None else settings.forecast.history_start,
        end.date()
        if end is not None
        else last_complete_local_day(today, timezone=settings.location.timezone),
    )
    with create_session_factory(settings.database)() as session:
        hourly_repository = SqlAlchemyWeatherActualsRepository(session)
        report = BuildDailyTargetsService(
            hourly_reader=hourly_repository,
            daily_repository=SqlAlchemyDailyActualsRepository(session),
        ).run(
            location_id=settings.location.id,
            timezone=settings.location.timezone,
            provider="open_meteo",
            interval=interval,
        )
    _emit(
        {
            "start_date": report.start_date,
            "end_date": report.end_date,
            "days_processed": report.days_processed,
            "rows_persisted": report.rows_persisted,
        },
        as_json,
    )


@features_app.command("build")
def features_build(
    as_of: Annotated[
        datetime,
        typer.Option(
            "--as-of",
            formats=["%Y-%m-%dT%H:%M:%S%z"],
            help="Timezone-aware issue cutoff",
        ),
    ],
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output")] = False,
) -> None:
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise typer.BadParameter("--as-of must contain an explicit UTC offset")
    settings = load_settings()
    location = Location(
        id=settings.location.id,
        name=settings.location.name,
        latitude=settings.location.latitude,
        longitude=settings.location.longitude,
        timezone=settings.location.timezone,
    )
    valid_date = as_of.astimezone(ZoneInfo(location.timezone)).date() + timedelta(days=1)
    with create_session_factory(settings.database)() as session:
        object_storage = S3ImmutableObjectStorage(settings.object_storage)
        report = BuildFeatureSnapshotService(
            hourly_reader=SqlAlchemyWeatherActualsRepository(session),
            storage=S3FeatureSnapshotStorage(
                object_storage,
                bucket="weather-features",
            ),
            contract=FeatureContract.from_settings(settings.features),
        ).run(
            location=location,
            provider="open_meteo",
            cutoff_time=as_of,
            valid_date=valid_date,
        )
    _emit(
        {
            "cutoff_time": report.vector.cutoff_time,
            "feature_timestamp": report.vector.feature_timestamp,
            "valid_date": report.vector.valid_date,
            "feature_count": len(report.vector.values),
            "feature_contract_version": report.vector.contract_version,
            "dataset_fingerprint": report.fingerprint,
            "object_uri": report.object_reference.uri,
        },
        as_json,
    )


def _train_target(target_group: TargetGroup, *, as_json: bool) -> None:
    settings = load_settings()
    today = datetime.now(ZoneInfo(settings.location.timezone)).date()
    data_end = last_complete_local_day(today, timezone=settings.location.timezone)
    with create_session_factory(settings.database)() as session:
        result = train_and_register(
            session=session,
            settings=settings,
            target_group=target_group,
            data_end=data_end,
        )
    _emit(
        {
            "target_group": target_group.value,
            "registered_model": result.artifact.registered_model,
            "version": result.artifact.version,
            "run_id": result.artifact.run_id,
            "decision": result.decision.decision_type,
            "champion": result.decision.approved,
        },
        as_json,
    )
    if not result.decision.approved:
        raise typer.Exit(code=1)


@train_app.command("temperature")
def train_temperature(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    _train_target(TargetGroup.TEMPERATURE, as_json=as_json)


@train_app.command("wind-gust")
def train_wind_gust(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    _train_target(TargetGroup.WIND_GUST, as_json=as_json)


@train_app.command("condition")
def train_condition(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    _train_target(TargetGroup.CONDITION, as_json=as_json)


@train_app.command("all")
def train_all(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    for target_group in TargetGroup:
        _train_target(target_group, as_json=as_json)


@replay_app.command("run")
def replay_run(
    mode: Annotated[ReplayMode, typer.Option("--mode")] = ReplayMode.FULL,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    today = datetime.now(ZoneInfo(settings.location.timezone)).date()
    data_end = last_complete_local_day(today, timezone=settings.location.timezone)
    with create_session_factory(settings.database)() as session:
        reports = run_operational_replay(
            session=session,
            settings=settings,
            mode=mode,
            data_end=data_end,
        )
    for report in reports:
        _emit(
            {
                "target_group": report.target_group.value,
                "mode": report.mode.value,
                "start_date": report.start_date,
                "end_date": report.end_date,
                "observations": report.observations,
                "model_versions": report.model_versions,
                "metrics": report.metrics,
                "run_id": report.run_id,
            },
            as_json,
        )


@benchmark_app.command("import-csv")
def benchmark_import_csv(
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    with create_session_factory(settings.database)() as session:
        result = ImportAnalystForecastsService(
            source=AnalystCsvForecastSource(),
            repository=SqlAlchemyBenchmarkRepository(session),
        ).run(path, expected_location_id=settings.location.id)
    _emit(
        {
            "rows_read": result.rows_read,
            "rows_inserted": result.rows_inserted,
            "source_uri": result.source_uri,
        },
        as_json,
    )


@forecast_app.command("create")
def forecast_create(
    issue_time: Annotated[
        datetime | None,
        typer.Option("--issue-time", formats=["%Y-%m-%dT%H:%M:%S%z"]),
    ] = None,
    idempotency_key: Annotated[str | None, typer.Option("--idempotency-key")] = None,
    refresh: Annotated[
        bool,
        typer.Option(
            "--refresh/--no-refresh",
            help="Refresh observations from the live provider before prediction",
        ),
    ] = True,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    resolved_issue_time = issue_time or datetime.now(UTC)
    if resolved_issue_time.tzinfo is None or resolved_issue_time.utcoffset() is None:
        raise typer.BadParameter("--issue-time must contain an explicit UTC offset")
    refresh_report = None
    with create_session_factory(settings.database)() as session:
        local_issue_date = resolved_issue_time.astimezone(
            ZoneInfo(settings.location.timezone)
        ).date()
        current_local_date = datetime.now(ZoneInfo(settings.location.timezone)).date()
        if refresh and local_issue_date >= current_local_date - timedelta(days=1):
            refresh_report = refresh_live_observations(
                session=session,
                settings=settings,
                cutoff_time=resolved_issue_time,
            )
        forecast = run_create_forecast(
            session=session,
            settings=settings,
            issue_time=resolved_issue_time,
            idempotency_key=idempotency_key,
        )
    payload = ForecastResponse.from_domain(forecast).model_dump(mode="json")
    if refresh_report is not None:
        payload["live_observations"] = {
            "rows_received": refresh_report.rows_received,
            "eligible_rows": refresh_report.eligible_rows,
            "rows_inserted": refresh_report.rows_inserted,
            "dataset_fingerprint": refresh_report.dataset_fingerprint,
        }
    _emit(payload, as_json)


@forecast_app.command("show")
def forecast_show(
    valid_date: Annotated[
        datetime | None,
        typer.Option("--date", formats=["%Y-%m-%d"]),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    with create_session_factory(settings.database)() as session:
        repository = SqlAlchemyForecastRepository(session)
        forecast = (
            repository.get(
                location_id=settings.location.id,
                valid_date=valid_date.date(),
            )
            if valid_date is not None
            else repository.latest(location_id=settings.location.id)
        )
    if forecast is None:
        console.print("Forecast not found", style="red")
        raise typer.Exit(code=1)
    _emit(ForecastResponse.from_domain(forecast).model_dump(mode="json"), as_json)


@forecast_app.command("compare")
def forecast_compare(
    valid_date: Annotated[
        datetime | None,
        typer.Option("--date", formats=["%Y-%m-%d"]),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    with create_session_factory(settings.database)() as session:
        forecast_repository = SqlAlchemyForecastRepository(session)
        forecast = (
            forecast_repository.get(
                location_id=settings.location.id,
                valid_date=valid_date.date(),
            )
            if valid_date is not None
            else forecast_repository.latest(location_id=settings.location.id)
        )
        if forecast is None:
            console.print("Forecast not found", style="red")
            raise typer.Exit(code=1)
        evaluations = SqlAlchemyEvaluationRepository(session).get(
            location_id=settings.location.id,
            valid_date=forecast.valid_date,
        )
    comparisons = compare_forecast_with_actuals(forecast, evaluations)
    payload = {
        "forecast_run_id": str(forecast.run_id),
        "issue_time": forecast.issue_time,
        "valid_date": forecast.valid_date,
        "actuals_available": bool(evaluations),
        "targets": [
            {
                "target": item.target,
                "prediction": item.prediction,
                "actual": item.actual,
                "signed_error": item.signed_error,
                "absolute_error": item.absolute_error,
                "correct": item.correct,
                "registered_model": item.registered_model,
                "model_version": item.model_version,
                "mlflow_run_id": item.mlflow_run_id,
            }
            for item in comparisons
        ],
    }
    if as_json:
        _emit(payload, True)
        return
    console.print(f"Forecast run: {forecast.run_id}")
    console.print(f"Issued: {forecast.issue_time}  Valid date: {forecast.valid_date}")
    table = Table(title="Forecast versus reference actual")
    table.add_column("Target")
    table.add_column("Prediction", justify="right")
    table.add_column("Actual", justify="right")
    table.add_column("Difference", justify="right")
    table.add_column("Model")
    for item in comparisons:
        if item.target == "weather_class":
            difference = (
                "pending" if item.correct is None else "correct" if item.correct else "incorrect"
            )
        else:
            difference = f"{item.signed_error:+.3f}" if item.signed_error is not None else "pending"
        prediction = (
            f"{item.prediction:.3f}" if isinstance(item.prediction, float) else str(item.prediction)
        )
        actual = (
            f"{item.actual:.3f}"
            if isinstance(item.actual, float)
            else str(item.actual)
            if item.actual is not None
            else "pending"
        )
        table.add_row(
            item.target,
            prediction,
            actual,
            difference,
            f"{item.registered_model.removeprefix('moscow-weather-')} v{item.model_version}",
        )
    console.print(table)
    if not evaluations:
        console.print(
            f"Reference actuals are not available yet. After {forecast.valid_date} has completed, "
            "run `make evaluate`, then `make forecast-compare`."
        )


@models_app.command("list")
def models_list(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    registry = MlflowModelRegistry(settings.mlflow)
    payload = {
        target.value: (
            {
                "version": artifact.version,
                "run_id": artifact.run_id,
                "uri": artifact.model_uri,
            }
            if (
                artifact := registry.resolve_alias(
                    model_name=target.registered_model_name,
                    alias="champion",
                )
            )
            else None
        )
        for target in TargetGroup
    }
    _emit({"models": payload}, as_json)


@models_app.command("show")
def models_show(
    model: Annotated[TargetGroup, typer.Option("--model")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    artifact = MlflowModelRegistry(settings.mlflow).resolve_alias(
        model_name=model.registered_model_name,
        alias="champion",
    )
    if artifact is None:
        console.print("Champion not found", style="red")
        raise typer.Exit(code=1)
    performance = MlflowPerformanceReader(settings.mlflow).get(model)
    _emit(
        {
            "target_group": model.value,
            "name": artifact.registered_model,
            "version": artifact.version,
            "run_id": artifact.run_id,
            "uri": artifact.model_uri,
            "performance": _performance_payload(performance),
        },
        as_json,
    )


@models_app.command("performance")
def models_performance(
    model: Annotated[TargetGroup | None, typer.Option("--model")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    reader = MlflowPerformanceReader(settings.mlflow)
    performances = (reader.get(model),) if model is not None else reader.list()
    if as_json:
        _emit(
            {"models": [_performance_payload(item) for item in performances]},
            True,
        )
        return
    _render_performance_table(performances)
    if model is not None:
        _render_metric_details(performances[0])


@models_app.command("sync-performance")
def models_sync_performance(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    reader = MlflowPerformanceReader(settings.mlflow)
    performances = reader.list()
    for performance in performances:
        reader.sync_to_refit_run(performance)
    _emit(
        {
            "synced_models": [
                {
                    "target_group": item.target_group.value,
                    "refit_run_id": item.refit_run_id,
                    "selection_run_id": item.selection_run_id,
                }
                for item in performances
            ]
        },
        as_json,
    )


@models_app.command("reload")
def models_reload(
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    manager = ChampionModelManager(
        registry=MlflowModelRegistry(settings.mlflow),
        settings=settings,
    )
    manager.reload()
    _emit({"reloaded": manager.ready}, as_json)


@app.command("evaluate")
def evaluate(
    start: Annotated[
        datetime | None,
        typer.Option("--start", formats=["%Y-%m-%d"]),
    ] = None,
    end: Annotated[
        datetime | None,
        typer.Option("--end", formats=["%Y-%m-%d"]),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    today = datetime.now(ZoneInfo(settings.location.timezone)).date()
    resolved_end = end.date() if end else today - timedelta(days=1)
    resolved_start = start.date() if start else resolved_end
    if resolved_end < resolved_start:
        raise typer.BadParameter("Evaluation end date precedes start date")
    with create_session_factory(settings.database)() as session:
        service = EvaluateForecastService(
            forecasts=SqlAlchemyForecastRepository(session),
            actuals=SqlAlchemyDailyActualsRepository(session),
            evaluations=SqlAlchemyEvaluationRepository(session),
        )
        report = service.run_range(
            location_id=settings.location.id,
            provider="open_meteo",
            start_date=resolved_start,
            end_date=resolved_end,
        )
    _emit(
        {
            "start_date": report.start_date,
            "end_date": report.end_date,
            "evaluation_rows": report.evaluation_rows,
            "evaluated_dates": [item.isoformat() for item in report.evaluated_dates],
            "missing_forecast_dates": [item.isoformat() for item in report.missing_forecast_dates],
            "missing_actual_dates": [item.isoformat() for item in report.missing_actual_dates],
        },
        as_json,
    )


@models_app.command("promote")
def models_promote(
    model: Annotated[TargetGroup, typer.Option("--model")],
    version: Annotated[str, typer.Option("--version")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    settings = load_settings()
    registry = MlflowModelRegistry(settings.mlflow)
    with create_session_factory(settings.database)() as session:
        ManualPromoteService(
            registry=registry,
            decisions=SqlAlchemyModelDecisionRepository(session),
        ).run(
            target_group=model,
            version=version,
            fixture=deterministic_model_input(settings),
        )
    _emit({"model": model.value, "champion_version": version}, as_json)


def _rollback_target(
    target_group: TargetGroup,
    *,
    as_json: bool,
) -> None:
    settings = load_settings()
    registry = MlflowModelRegistry(settings.mlflow)
    champion = registry.resolve_alias(
        model_name=target_group.registered_model_name,
        alias="champion",
    )
    previous = registry.resolve_alias(
        model_name=target_group.registered_model_name,
        alias="previous_champion",
    )
    if champion is None or previous is None:
        raise typer.BadParameter(f"Champion history is incomplete for {target_group.value}")
    with create_session_factory(settings.database)() as session:
        evaluations = SqlAlchemyEvaluationRepository(session)
        champion_losses, previous_losses, start, end = evaluations.paired_version_losses(
            registered_model=target_group.registered_model_name,
            champion_version=champion.version,
            previous_version=previous.version,
        )
        degraded_windows = 0
        for champion_loss, previous_loss in zip(
            reversed(champion_losses),
            reversed(previous_losses),
            strict=True,
        ):
            if champion_loss <= previous_loss:
                break
            degraded_windows += 1
        improvement = float((champion_losses - previous_losses).mean())
        decision = RollbackService(
            registry=registry,
            decisions=SqlAlchemyModelDecisionRepository(session),
            settings=settings.rollback,
        ).run(
            RollbackRequest(
                target_group=target_group,
                degraded_windows=degraded_windows,
                previous_champion_improvement=improvement,
                data_quality_passed=not SqlAlchemyDataQualityRepository(
                    session
                ).has_critical_failures(),
                evaluation_start=start,
                evaluation_end=end,
                fixture=deterministic_model_input(settings),
            )
        )
    _emit(
        {
            "model": target_group.value,
            "decision": decision.decision_type,
            "rolled_back": decision.approved,
            "reason": decision.reason,
        },
        as_json,
    )
    if not decision.approved:
        raise typer.Exit(code=1)


@models_app.command("rollback")
def models_rollback(
    model: Annotated[str, typer.Option("--model")],
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    targets = tuple(TargetGroup) if model == "all" else (TargetGroup(model),)
    for target_group in targets:
        _rollback_target(target_group, as_json=as_json)


if __name__ == "__main__":
    app()
