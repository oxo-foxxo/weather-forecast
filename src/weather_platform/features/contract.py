from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256

from weather_platform.config.settings import FeatureSettings
from weather_platform.domain.weather import DailyActual

FeatureValue = float | int | str
TARGET_NAMES = frozenset(
    {
        "temperature_min",
        "temperature_mean",
        "temperature_max",
        "wind_gust_max",
        "weather_class",
    }
)


class FeatureContractViolation(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class FeatureContract:
    version: str
    lags_hours: tuple[int, ...]
    rolling_windows_hours: tuple[int, ...]
    categorical_windows_hours: tuple[int, ...]
    minimum_history_hours: int

    @classmethod
    def from_settings(cls, settings: FeatureSettings) -> FeatureContract:
        return cls(
            version=settings.contract_version,
            lags_hours=settings.lags_hours,
            rolling_windows_hours=settings.rolling_windows_hours,
            categorical_windows_hours=settings.categorical_windows_hours,
            minimum_history_hours=settings.minimum_history_hours,
        )


@dataclass(frozen=True, slots=True)
class FeatureVector:
    contract_version: str
    cutoff_time: datetime
    feature_timestamp: datetime
    valid_date: date
    values: tuple[tuple[str, FeatureValue], ...]

    def __post_init__(self) -> None:
        if self.cutoff_time.tzinfo is None or self.cutoff_time.utcoffset() is None:
            raise FeatureContractViolation("Feature cutoff must be timezone-aware")
        if self.feature_timestamp.tzinfo is None or self.feature_timestamp.utcoffset() is None:
            raise FeatureContractViolation("Feature timestamp must be timezone-aware")
        if self.feature_timestamp > self.cutoff_time:
            raise FeatureContractViolation("Feature timestamp exceeds cutoff")
        names = tuple(name for name, _ in self.values)
        if len(names) != len(set(names)):
            raise FeatureContractViolation("Feature names must be unique")
        leaked = TARGET_NAMES.intersection(names)
        if leaked:
            raise FeatureContractViolation(f"Targets leaked into features: {sorted(leaked)}")

    def as_dict(self) -> dict[str, FeatureValue]:
        return dict(self.values)


@dataclass(frozen=True, slots=True)
class TrainingExample:
    features: FeatureVector
    targets: DailyActual

    def __post_init__(self) -> None:
        if self.features.valid_date != self.targets.valid_date:
            raise FeatureContractViolation("Feature and target valid dates do not match")


def feature_vector_fingerprint(vector: FeatureVector) -> str:
    manifest = {
        "contract_version": vector.contract_version,
        "cutoff_time": vector.cutoff_time.isoformat(),
        "feature_timestamp": vector.feature_timestamp.isoformat(),
        "valid_date": vector.valid_date.isoformat(),
        "values": vector.values,
    }
    return sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
