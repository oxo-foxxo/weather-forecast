from __future__ import annotations

import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from functools import lru_cache
from typing import Annotated
from uuid import uuid4

import anyio
import structlog
from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.orm import Session, sessionmaker

from weather_platform.api.schemas import (
    AlertmanagerWebhook,
    ChampionResponse,
    CreateForecastRequest,
    EvaluationItemResponse,
    EvaluationResponse,
    EvaluationSummaryResponse,
    ForecastResponse,
    HealthStatus,
    LiveHealthResponse,
    ProblemDetail,
    ReadyHealthResponse,
    SystemStatusResponse,
)
from weather_platform.application.feature_snapshot import BuildFeatureSnapshotService
from weather_platform.application.forecasting import CreateForecastService, ModelNotInitialized
from weather_platform.application.system_status import SystemStatus, get_system_status
from weather_platform.config import AppSettings, load_settings
from weather_platform.domain.bootstrap import BootstrapPhase
from weather_platform.domain.weather import Location
from weather_platform.features.contract import FeatureContract
from weather_platform.infrastructure.database import create_session_factory
from weather_platform.infrastructure.database.evaluation_repository import (
    SqlAlchemyEvaluationRepository,
)
from weather_platform.infrastructure.database.forecast_repository import (
    SqlAlchemyForecastRepository,
)
from weather_platform.infrastructure.database.weather_repository import (
    SqlAlchemyWeatherActualsRepository,
)
from weather_platform.infrastructure.mlflow import MlflowModelRegistry
from weather_platform.infrastructure.mlflow.tracking import _git_commit
from weather_platform.infrastructure.object_storage import (
    S3FeatureSnapshotStorage,
    S3ImmutableObjectStorage,
)
from weather_platform.logging import configure_logging
from weather_platform.modeling.types import TargetGroup
from weather_platform.monitoring import METRICS
from weather_platform.monitoring.alerts import StructuredLogAlertPublisher
from weather_platform.services import ChampionModelManager


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    return load_settings()


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    return create_session_factory(get_settings().database)


@lru_cache(maxsize=1)
def get_model_manager() -> ChampionModelManager:
    settings = get_settings()
    return ChampionModelManager(
        registry=MlflowModelRegistry(settings.mlflow),
        settings=settings,
    )


def initialize_serving_state() -> None:
    with get_session_factory()() as session:
        system_status = get_system_status(session)
    if system_status.phase is BootstrapPhase.SERVING_READY:
        get_model_manager().reload()


@asynccontextmanager
async def application_lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        await anyio.to_thread.run_sync(initialize_serving_state)
    except Exception:
        structlog.get_logger(__name__).exception("serving_state_initialization_failed")
    yield


def database_session() -> Iterator[Session]:
    with get_session_factory()() as session:
        yield session


DatabaseSession = Annotated[Session, Depends(database_session)]
ModelManager = Annotated[ChampionModelManager, Depends(get_model_manager)]


def current_status(session: DatabaseSession) -> SystemStatus:
    return get_system_status(session)


CurrentStatus = Annotated[SystemStatus, Depends(current_status)]


def forecast_service(
    session: DatabaseSession,
    manager: ModelManager,
) -> CreateForecastService:
    settings = get_settings()
    object_storage = S3ImmutableObjectStorage(settings.object_storage)
    return CreateForecastService(
        features=BuildFeatureSnapshotService(
            hourly_reader=SqlAlchemyWeatherActualsRepository(session),
            storage=S3FeatureSnapshotStorage(object_storage, bucket="weather-features"),
            contract=FeatureContract.from_settings(settings.features),
        ),
        champions=manager,
        forecasts=SqlAlchemyForecastRepository(session),
        git_commit_sha=_git_commit(),
    )


ForecastService = Annotated[CreateForecastService, Depends(forecast_service)]


def _location(settings: AppSettings) -> Location:
    return Location(
        id=settings.location.id,
        name=settings.location.name,
        latitude=settings.location.latitude,
        longitude=settings.location.longitude,
        timezone=settings.location.timezone,
    )


def _problem(
    *,
    status_code: int,
    title: str,
    detail: str,
    code: str,
    phase: BootstrapPhase,
) -> JSONResponse:
    body = ProblemDetail(
        type=f"https://weather.local/problems/{code.lower()}",
        title=title,
        status=status_code,
        detail=detail,
        code=code,
        phase=phase,
    )
    return JSONResponse(status_code=status_code, content=body.model_dump(mode="json"))


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(
        settings.logging,
        service="weather-api",
        environment=settings.environment,
    )
    application = FastAPI(
        title="Moscow Weather Platform API",
        version="0.1.0",
        docs_url="/docs",
        redoc_url=None,
        lifespan=application_lifespan,
    )

    @application.middleware("http")
    async def observe_request(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        structlog.contextvars.bind_contextvars(correlation_id=request_id)
        started = time.perf_counter()
        response_status = 500
        try:
            response = await call_next(request)
            response_status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            route = request.scope.get("route")
            route_path = getattr(route, "path", "unmatched")
            method = request.method
            METRICS.api_requests.labels(method, route_path, str(response_status)).inc()
            METRICS.api_request_duration.labels(method, route_path).observe(
                time.perf_counter() - started
            )
            if response_status >= 400:
                METRICS.api_errors.labels(f"http_{response_status}").inc()
            structlog.contextvars.clear_contextvars()

    health = APIRouter(prefix="/health", tags=["health"])
    forecasts = APIRouter(prefix="/v1/forecasts", tags=["forecasts"])
    models = APIRouter(prefix="/v1/models", tags=["models"])
    evaluations = APIRouter(prefix="/v1/evaluations", tags=["evaluations"])

    @health.get("/live", response_model=LiveHealthResponse)
    def live() -> LiveHealthResponse:
        return LiveHealthResponse(status=HealthStatus.HEALTHY)

    @health.get("/ready", response_model=ReadyHealthResponse)
    def ready(system: CurrentStatus, manager: ModelManager) -> ReadyHealthResponse:
        is_ready = system.ready and manager.ready
        METRICS.api_ready.set(float(is_ready))
        return ReadyHealthResponse(
            status=HealthStatus.HEALTHY if is_ready else HealthStatus.NOT_READY,
            phase=system.phase,
            detail=(
                system.detail if not system.ready or is_ready else "Champion models are not loaded"
            ),
        )

    @application.get(
        "/v1/system/status",
        response_model=SystemStatusResponse,
        tags=["system"],
    )
    def system_status(
        system: CurrentStatus,
        manager: ModelManager,
    ) -> SystemStatusResponse:
        is_ready = system.ready and manager.ready
        METRICS.api_ready.set(float(is_ready))
        return SystemStatusResponse(
            initialization_phase=system.phase,
            ready=is_ready,
            location_id=settings.location.id,
            detail=system.detail if is_ready else "Champion models are not loaded",
        )

    @forecasts.post(
        "",
        response_model=ForecastResponse,
        responses={status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ProblemDetail}},
    )
    def create_forecast(
        request: CreateForecastRequest,
        system: CurrentStatus,
        manager: ModelManager,
        service: ForecastService,
    ) -> ForecastResponse | JSONResponse:
        if not system.ready or not manager.ready:
            return _problem(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                title="Model not initialized",
                detail=system.detail,
                code="ModelNotInitialized",
                phase=system.phase,
            )
        try:
            forecast = service.run(
                location=_location(settings),
                issue_time=request.issue_time or datetime.now(UTC),
                idempotency_key=request.idempotency_key,
            )
        except ModelNotInitialized as exc:
            return _problem(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                title="Model not initialized",
                detail=str(exc),
                code="ModelNotInitialized",
                phase=system.phase,
            )
        METRICS.forecast_created_timestamp.set(forecast.issue_time.timestamp())
        METRICS.forecast_missing_targets.set(0)
        return ForecastResponse.from_domain(forecast)

    @forecasts.get("/latest", response_model=ForecastResponse)
    def latest_forecast(session: DatabaseSession) -> ForecastResponse:
        forecast = SqlAlchemyForecastRepository(session).latest(location_id=settings.location.id)
        if forecast is None:
            raise HTTPException(status_code=404, detail="Forecast not found")
        return ForecastResponse.from_domain(forecast)

    @forecasts.get("/{valid_date}", response_model=ForecastResponse)
    def forecast_by_date(
        valid_date: date,
        session: DatabaseSession,
    ) -> ForecastResponse:
        forecast = SqlAlchemyForecastRepository(session).get(
            location_id=settings.location.id,
            valid_date=valid_date,
        )
        if forecast is None:
            raise HTTPException(status_code=404, detail="Forecast not found")
        return ForecastResponse.from_domain(forecast)

    @models.get("/champions", response_model=list[ChampionResponse])
    def champions(manager: ModelManager) -> list[ChampionResponse]:
        registry = MlflowModelRegistry(settings.mlflow)
        return [
            ChampionResponse(
                target_group=target_group.value,
                name=target_group.registered_model_name,
                version=artifact.version if artifact else None,
                run_id=artifact.run_id if artifact else None,
                loaded=manager.ready,
            )
            for target_group in TargetGroup
            for artifact in [
                registry.resolve_alias(
                    model_name=target_group.registered_model_name,
                    alias="champion",
                )
            ]
        ]

    @models.get("/{model_name}", response_model=ChampionResponse)
    def model(model_name: TargetGroup, manager: ModelManager) -> ChampionResponse:
        artifact = MlflowModelRegistry(settings.mlflow).resolve_alias(
            model_name=model_name.registered_model_name,
            alias="champion",
        )
        return ChampionResponse(
            target_group=model_name.value,
            name=model_name.registered_model_name,
            version=artifact.version if artifact else None,
            run_id=artifact.run_id if artifact else None,
            loaded=manager.ready,
        )

    @evaluations.get("/latest", response_model=EvaluationResponse)
    def latest_evaluation(session: DatabaseSession) -> EvaluationResponse:
        items = SqlAlchemyEvaluationRepository(session).latest(location_id=settings.location.id)
        if not items:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        return EvaluationResponse(
            valid_date=items[0].valid_date,
            evaluations=[EvaluationItemResponse.from_domain(item) for item in items],
        )

    @evaluations.get("/summary", response_model=EvaluationSummaryResponse)
    def evaluation_summary(
        start_date: date,
        end_date: date,
        session: DatabaseSession,
    ) -> EvaluationSummaryResponse:
        if end_date < start_date:
            raise HTTPException(status_code=422, detail="Invalid evaluation interval")
        metrics = SqlAlchemyEvaluationRepository(session).summary(
            location_id=settings.location.id,
            start_date=start_date,
            end_date=end_date,
        )
        return EvaluationSummaryResponse(
            start_date=start_date,
            end_date=end_date,
            metrics=metrics,
        )

    @evaluations.get("/{valid_date}", response_model=EvaluationResponse)
    def evaluation_by_date(
        valid_date: date,
        session: DatabaseSession,
    ) -> EvaluationResponse:
        items = SqlAlchemyEvaluationRepository(session).get(
            location_id=settings.location.id,
            valid_date=valid_date,
        )
        if not items:
            raise HTTPException(status_code=404, detail="Evaluation not found")
        return EvaluationResponse(
            valid_date=valid_date,
            evaluations=[EvaluationItemResponse.from_domain(item) for item in items],
        )

    @application.post("/internal/models/reload", status_code=status.HTTP_204_NO_CONTENT)
    def reload_models(
        manager: ModelManager,
        service_token: Annotated[str, Header(alias="X-Service-Token")],
    ) -> Response:
        expected = settings.api.internal_service_token.get_secret_value()
        if not secrets.compare_digest(service_token, expected):
            raise HTTPException(status_code=403, detail="Invalid service token")
        manager.reload()
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @application.post("/internal/alerts", status_code=status.HTTP_204_NO_CONTENT)
    def receive_alerts(payload: AlertmanagerWebhook) -> Response:
        publisher = StructuredLogAlertPublisher()
        for alert in payload.alerts:
            publisher.publish(
                alert_name=alert.labels.get("alertname", "unknown"),
                severity=alert.labels.get("severity", "unknown"),
                status=alert.status,
                summary=alert.annotations.get("summary", "No summary"),
            )
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @application.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    application.include_router(health)
    application.include_router(forecasts)
    application.include_router(models)
    application.include_router(evaluations)
    return application


app = create_app()
