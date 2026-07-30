from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from weather_platform.domain.weather import HourlyWeather
from weather_platform.features.contract import FeatureVector


@dataclass(frozen=True, slots=True)
class ObjectReference:
    bucket: str
    key: str
    uri: str
    sha256: str


class ImmutableObjectStorage(Protocol):
    def put_if_absent(
        self,
        *,
        bucket: str,
        key: str,
        payload: bytes,
        content_type: str,
        metadata: dict[str, str],
    ) -> ObjectReference: ...


class CuratedWeatherStorage(Protocol):
    def persist(
        self,
        *,
        rows: tuple[HourlyWeather, ...],
        fingerprint: str,
        source_version: str,
        provider_units: tuple[tuple[str, str], ...],
        conversion_metadata: tuple[tuple[str, str], ...],
    ) -> tuple[ObjectReference, ...]: ...


class FeatureSnapshotStorage(Protocol):
    def persist(
        self,
        *,
        vector: FeatureVector,
        fingerprint: str,
    ) -> ObjectReference: ...
