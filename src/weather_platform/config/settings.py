from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Literal
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _deep_merge(base: dict[str, object], override: Mapping[str, object]) -> dict[str, object]:
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = value
    return merged


class YamlSettingsSource(PydanticBaseSettingsSource):
    def get_field_value(
        self,
        field: FieldInfo,
        field_name: str,
    ) -> tuple[object, str, bool]:
        values = self()
        return values.get(field_name), field_name, False

    def __call__(self) -> dict[str, object]:
        profile = os.getenv("WEATHER_CONFIG_PROFILE", "base")
        config_dir = PROJECT_ROOT / "config"
        base_values = self._read_yaml(config_dir / "base.yaml")
        if profile == "base":
            return base_values
        return _deep_merge(base_values, self._read_yaml(config_dir / f"{profile}.yaml"))

    @staticmethod
    def _read_yaml(path: Path) -> dict[str, object]:
        if not path.is_file():
            raise ValueError(f"Configuration profile does not exist: {path.name}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Configuration file must contain a mapping: {path.name}")
        return raw


class LocationSettings(BaseModel):
    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    timezone: str

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"Unknown IANA timezone: {value}") from exc
        return value


class ForecastSettings(BaseModel):
    issue_hour: int = Field(ge=0, le=23)
    issue_minute: int = Field(ge=0, le=59)
    history_start: date
    minimum_history_years: int = Field(ge=1)
    preferred_history_years: int = Field(ge=1)
    holdout_days: int = Field(ge=30)
    replay_mode: Literal["fast", "full"]

    @model_validator(mode="after")
    def validate_history_preferences(self) -> ForecastSettings:
        if self.preferred_history_years < self.minimum_history_years:
            raise ValueError("preferred_history_years cannot be lower than minimum_history_years")
        return self


class DatabaseSettings(BaseModel):
    host: str
    port: int = Field(ge=1, le=65535)
    name: str
    user: str
    password: SecretStr

    @property
    def sqlalchemy_url(self) -> str:
        user = quote(self.user, safe="")
        password = quote(self.password.get_secret_value(), safe="")
        name = quote(self.name, safe="")
        return f"postgresql+psycopg://{user}:{password}@{self.host}:{self.port}/{name}"


class ObjectStorageSettings(BaseModel):
    endpoint_url: str
    region: str
    access_key: str
    secret_key: SecretStr
    secure: bool = False
    buckets: tuple[str, ...]

    @field_validator("buckets")
    @classmethod
    def validate_buckets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) != len(set(value)):
            raise ValueError("Object-storage bucket names must be unique")
        return value


class MlflowSettings(BaseModel):
    tracking_uri: str
    s3_endpoint_url: str
    registry_uri: str


class TemperatureWeights(BaseModel):
    minimum: float = Field(ge=0)
    mean: float = Field(ge=0)
    maximum: float = Field(ge=0)

    @model_validator(mode="after")
    def validate_total(self) -> TemperatureWeights:
        if abs(self.minimum + self.mean + self.maximum - 1.0) > 1e-9:
            raise ValueError("Temperature metric weights must sum to one")
        return self


class ModelingSettings(BaseModel):
    random_seed: int
    cv_splits: int = Field(ge=2)
    minimum_train_days: int = Field(ge=7)
    validation_days: int = Field(ge=1)
    optuna_trials: int = Field(ge=1)
    optuna_timeout_seconds: int = Field(ge=1)
    temperature_weights: TemperatureWeights
    wind_upper_quantile: float = Field(gt=0, lt=1)
    moving_block_length: int = Field(ge=2)
    moving_block_samples: int = Field(ge=20)
    enabled_candidates: tuple[Literal["linear", "hist_gradient_boosting", "catboost"], ...]
    search_spaces: dict[str, float]

    @field_validator("enabled_candidates")
    @classmethod
    def validate_candidates(
        cls,
        value: tuple[Literal["linear", "hist_gradient_boosting", "catboost"], ...],
    ) -> tuple[Literal["linear", "hist_gradient_boosting", "catboost"], ...]:
        if not value or len(value) != len(set(value)):
            raise ValueError("Model candidates must be non-empty and unique")
        return value

    @model_validator(mode="after")
    def validate_search_spaces(self) -> ModelingSettings:
        pairs = (
            ("linear_alpha_min", "linear_alpha_max"),
            ("hist_learning_rate_min", "hist_learning_rate_max"),
            ("hist_max_leaf_nodes_min", "hist_max_leaf_nodes_max"),
            ("catboost_depth_min", "catboost_depth_max"),
            ("catboost_learning_rate_min", "catboost_learning_rate_max"),
        )
        for lower_name, upper_name in pairs:
            lower = self.search_spaces.get(lower_name)
            upper = self.search_spaces.get(upper_name)
            if lower is None or upper is None or lower <= 0 or upper < lower:
                raise ValueError(f"Invalid modeling search-space bounds: {lower_name}")
        return self


class PromotionSettings(BaseModel):
    minimum_primary_improvement: float
    maximum_secondary_regression_degradation: float = Field(ge=0)
    maximum_secondary_classification_degradation: float = Field(ge=0)
    confidence_level: float = Field(gt=0.5, lt=1)
    require_confidence_interval: bool


class RollbackSettings(BaseModel):
    degraded_windows_required: int = Field(ge=2)
    minimum_primary_improvement: float = Field(ge=0)


class DriftSettings(BaseModel):
    psi_warning: float = Field(gt=0)
    psi_critical: float = Field(gt=0)
    ks_warning: float = Field(gt=0)
    mean_shift_warning: float = Field(gt=0)
    prediction_drift_warning: float = Field(gt=0)

    @model_validator(mode="after")
    def validate_thresholds(self) -> DriftSettings:
        if self.psi_critical <= self.psi_warning:
            raise ValueError("Critical PSI threshold must exceed warning threshold")
        return self


class AirflowSettings(BaseModel):
    base_url: str


class ApiSettings(BaseModel):
    host: str
    port: int = Field(ge=1, le=65535)
    internal_service_token: SecretStr


class LoggingSettings(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"]
    json_output: bool = Field(alias="json")


class WeatherSourcesSettings(BaseModel):
    historical_base_url: str
    live_base_url: str
    historical_forecast_base_url: str
    previous_runs_base_url: str
    historical_model: str
    timeout_seconds: float = Field(gt=0)
    max_attempts: int = Field(ge=1, le=10)
    backoff_min_seconds: float = Field(ge=0)
    backoff_max_seconds: float = Field(ge=0)
    historical_chunk_days: int = Field(ge=1, le=366)

    @model_validator(mode="after")
    def validate_backoff(self) -> WeatherSourcesSettings:
        if self.backoff_max_seconds < self.backoff_min_seconds:
            raise ValueError("backoff_max_seconds cannot be lower than backoff_min_seconds")
        return self


class FeatureSettings(BaseModel):
    contract_version: str = Field(min_length=1)
    lags_hours: tuple[int, ...]
    rolling_windows_hours: tuple[int, ...]
    categorical_windows_hours: tuple[int, ...]
    minimum_history_hours: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_windows(self) -> FeatureSettings:
        groups = (
            self.lags_hours,
            self.rolling_windows_hours,
            self.categorical_windows_hours,
        )
        if any(not values or any(value < 1 for value in values) for values in groups):
            raise ValueError("Feature lags and windows must contain positive values")
        if any(tuple(sorted(set(values))) != values for values in groups):
            raise ValueError("Feature lags and windows must be sorted and unique")
        required_history = max(max(self.lags_hours) + 1, max(self.rolling_windows_hours))
        if self.minimum_history_hours < required_history:
            raise ValueError("minimum_history_hours must cover every lag and rolling window")
        if max(self.categorical_windows_hours) > self.minimum_history_hours:
            raise ValueError("Categorical windows exceed minimum_history_hours")
        return self


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="WEATHER_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    environment: str
    location: LocationSettings
    forecast: ForecastSettings
    weather_sources: WeatherSourcesSettings
    features: FeatureSettings
    database: DatabaseSettings
    object_storage: ObjectStorageSettings
    mlflow: MlflowSettings
    modeling: ModelingSettings
    promotion: PromotionSettings
    rollback: RollbackSettings
    drift: DriftSettings
    airflow: AirflowSettings
    api: ApiSettings
    logging: LoggingSettings

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlSettingsSource(settings_cls),
            file_secret_settings,
        )


def load_settings(*, environment: str | None = None) -> AppSettings:
    if environment is None:
        return AppSettings()
    return AppSettings(environment=environment)
