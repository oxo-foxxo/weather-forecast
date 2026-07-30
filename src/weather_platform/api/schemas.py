from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from weather_platform.domain.bootstrap import BootstrapPhase
from weather_platform.domain.evaluation import ForecastEvaluation
from weather_platform.domain.forecast import Forecast
from weather_platform.domain.weather import WeatherClass


class StrictSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HealthStatus(StrEnum):
    HEALTHY = "healthy"
    NOT_READY = "not_ready"


class LiveHealthResponse(StrictSchema):
    status: HealthStatus


class ReadyHealthResponse(StrictSchema):
    status: HealthStatus
    phase: BootstrapPhase
    detail: str


class SystemStatusResponse(StrictSchema):
    initialization_phase: BootstrapPhase
    ready: bool
    location_id: str
    detail: str


class CreateForecastRequest(StrictSchema):
    idempotency_key: str | None = Field(default=None, min_length=8, max_length=128)
    issue_time: datetime | None = None


class LocationResponse(StrictSchema):
    id: str
    name: str
    latitude: float
    longitude: float
    timezone: str


class TemperatureResponse(StrictSchema):
    minimum: float
    mean: float
    maximum: float


class ConditionResponse(StrictSchema):
    label: WeatherClass
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[WeatherClass, float]


class ModelIdentityResponse(StrictSchema):
    name: str
    version: str
    run_id: str


class ForecastResponse(StrictSchema):
    location: LocationResponse
    issue_time: datetime
    valid_date: date
    temperature_c: TemperatureResponse
    wind_gust_max_mps: float = Field(ge=0)
    condition: ConditionResponse
    models: dict[str, ModelIdentityResponse]
    feature_contract_version: str
    forecast_run_id: UUID

    @classmethod
    def from_domain(cls, forecast: Forecast) -> ForecastResponse:
        return cls(
            location=LocationResponse(
                id=forecast.location.id,
                name=forecast.location.name,
                latitude=forecast.location.latitude,
                longitude=forecast.location.longitude,
                timezone=forecast.location.timezone,
            ),
            issue_time=forecast.issue_time,
            valid_date=forecast.valid_date,
            temperature_c=TemperatureResponse(
                minimum=forecast.temperature.minimum,
                mean=forecast.temperature.mean,
                maximum=forecast.temperature.maximum,
            ),
            wind_gust_max_mps=forecast.wind_gust_max_mps,
            condition=ConditionResponse(
                label=forecast.condition.label,
                confidence=forecast.condition.confidence,
                probabilities=dict(forecast.condition.probabilities),
            ),
            models={
                key: ModelIdentityResponse(
                    name=value.name,
                    version=value.version,
                    run_id=value.run_id,
                )
                for key, value in forecast.models
            },
            feature_contract_version=forecast.feature_contract_version,
            forecast_run_id=forecast.run_id,
        )


class ChampionResponse(StrictSchema):
    target_group: str
    name: str
    version: str | None
    run_id: str | None
    loaded: bool


class EvaluationItemResponse(StrictSchema):
    forecast_run_id: UUID
    registered_model: str
    model_version: str
    valid_date: date
    target: str
    actual: float | str
    prediction: float | str
    error_fields: dict[str, float]
    evaluated_at: datetime

    @classmethod
    def from_domain(cls, evaluation: ForecastEvaluation) -> EvaluationItemResponse:
        return cls(
            forecast_run_id=evaluation.forecast_run_id,
            registered_model=evaluation.model.name,
            model_version=evaluation.model.version,
            valid_date=evaluation.valid_date,
            target=evaluation.target,
            actual=evaluation.actual,
            prediction=evaluation.prediction,
            error_fields=dict(evaluation.error_fields),
            evaluated_at=evaluation.evaluated_at,
        )


class EvaluationResponse(StrictSchema):
    valid_date: date
    evaluations: list[EvaluationItemResponse]


class EvaluationSummaryResponse(StrictSchema):
    start_date: date
    end_date: date
    metrics: dict[str, float]


class AlertItem(StrictSchema):
    status: str
    labels: dict[str, str]
    annotations: dict[str, str] = Field(default_factory=dict)
    starts_at: datetime | None = Field(default=None, alias="startsAt")
    ends_at: datetime | None = Field(default=None, alias="endsAt")
    generator_url: str | None = Field(default=None, alias="generatorURL")
    fingerprint: str | None = None


class AlertmanagerWebhook(StrictSchema):
    version: str
    group_key: str = Field(alias="groupKey")
    truncated_alerts: int = Field(alias="truncatedAlerts")
    status: str
    receiver: str
    group_labels: dict[str, str] = Field(alias="groupLabels")
    common_labels: dict[str, str] = Field(alias="commonLabels")
    common_annotations: dict[str, str] = Field(alias="commonAnnotations")
    external_url: str = Field(alias="externalURL")
    alerts: list[AlertItem]


class ProblemDetail(StrictSchema):
    type: str
    title: str
    status: int
    detail: str
    code: str
    phase: BootstrapPhase
