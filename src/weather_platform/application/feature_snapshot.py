from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from weather_platform.application.ports.object_storage import (
    FeatureSnapshotStorage,
    ObjectReference,
)
from weather_platform.application.ports.weather_repository import HourlyWeatherReader
from weather_platform.domain.weather import WEATHER_CONTRACT_VERSION, Location
from weather_platform.features.builder import PointInTimeFeatureBuilder
from weather_platform.features.contract import (
    FeatureContract,
    FeatureVector,
    feature_vector_fingerprint,
)


@dataclass(frozen=True, slots=True)
class FeatureSnapshotReport:
    vector: FeatureVector
    fingerprint: str
    object_reference: ObjectReference


class BuildFeatureSnapshotService:
    def __init__(
        self,
        *,
        hourly_reader: HourlyWeatherReader,
        storage: FeatureSnapshotStorage,
        contract: FeatureContract,
    ) -> None:
        self._hourly_reader = hourly_reader
        self._storage = storage
        self._contract = contract
        self._builder = PointInTimeFeatureBuilder(contract)

    def run(
        self,
        *,
        location: Location,
        provider: str,
        cutoff_time: datetime,
        valid_date: date,
    ) -> FeatureSnapshotReport:
        if cutoff_time.tzinfo is None or cutoff_time.utcoffset() is None:
            raise ValueError("Feature snapshot cutoff must be timezone-aware")
        cutoff_utc = cutoff_time.astimezone(UTC)
        start = cutoff_utc - timedelta(hours=self._contract.minimum_history_hours + 1)
        rows = self._hourly_reader.load_hourly(
            location_id=location.id,
            provider=provider,
            contract_version=WEATHER_CONTRACT_VERSION,
            start=start,
            end_exclusive=cutoff_utc + timedelta(microseconds=1),
        )
        vector = self._builder.build(
            rows,
            cutoff_time=cutoff_time,
            valid_date=valid_date,
            location=location,
        )
        fingerprint = feature_vector_fingerprint(vector)
        reference = self._storage.persist(vector=vector, fingerprint=fingerprint)
        return FeatureSnapshotReport(
            vector=vector,
            fingerprint=fingerprint,
            object_reference=reference,
        )
