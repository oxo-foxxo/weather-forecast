from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256

from weather_platform.application.data_quality import evaluate_live_hourly_batch
from weather_platform.application.dataset_artifacts import (
    dataset_fingerprint,
    raw_object_key,
    request_fingerprint,
)
from weather_platform.application.ports.object_storage import (
    CuratedWeatherStorage,
    ImmutableObjectStorage,
)
from weather_platform.application.ports.weather_repository import (
    DataQualityRepository,
    WeatherActualsRepository,
)
from weather_platform.application.ports.weather_sources import (
    LiveWeatherRequest,
    LiveWeatherSource,
    WeatherResponseNormalizer,
)
from weather_platform.domain.weather import (
    WEATHER_CONTRACT_VERSION,
    Location,
    WeatherInterval,
)


@dataclass(frozen=True, slots=True)
class LiveIngestionReport:
    rows_received: int
    eligible_rows: int
    rows_inserted: int
    raw_uri: str
    curated_uris: tuple[str, ...]
    dataset_fingerprint: str


class LiveObservationIngestionService:
    def __init__(
        self,
        *,
        source: LiveWeatherSource,
        normalizer: WeatherResponseNormalizer,
        object_storage: ImmutableObjectStorage,
        curated_storage: CuratedWeatherStorage,
        actuals_repository: WeatherActualsRepository,
        quality_repository: DataQualityRepository,
        raw_bucket: str,
    ) -> None:
        self._source = source
        self._normalizer = normalizer
        self._object_storage = object_storage
        self._curated_storage = curated_storage
        self._actuals_repository = actuals_repository
        self._quality_repository = quality_repository
        self._raw_bucket = raw_bucket

    def run(
        self,
        *,
        location: Location,
        interval: WeatherInterval,
        cutoff_time: datetime,
    ) -> LiveIngestionReport:
        if cutoff_time.tzinfo is None or cutoff_time.utcoffset() is None:
            raise ValueError("Live-ingestion cutoff must be timezone-aware")
        raw = self._source.fetch(
            LiveWeatherRequest(
                location=location,
                start_date=interval.start_date,
                end_date=interval.end_date,
            )
        )
        payload_digest = sha256(raw.payload).hexdigest()
        request_id = request_fingerprint(
            raw.request_url,
            raw.request_parameters,
            payload_digest,
        )
        raw_reference = self._object_storage.put_if_absent(
            bucket=self._raw_bucket,
            key=raw_object_key(
                provider=raw.provider,
                dataset=raw.dataset,
                fetched_at=raw.fetched_at,
                request_id=request_id,
            ),
            payload=raw.payload,
            content_type="application/json",
            metadata={
                "provider": raw.provider,
                "dataset": raw.dataset,
                "source-version": raw.source_version,
                "request-id": request_id,
            },
        )
        batch = self._normalizer.normalize(
            raw,
            location_id=location.id,
            interval=interval,
        )
        eligible = tuple(
            row for row in batch.rows if row.observed_at <= cutoff_time.astimezone(UTC)
        )
        if not eligible:
            raise ValueError("Live provider returned no observations at or before cutoff")
        quality = evaluate_live_hourly_batch(
            eligible,
            WeatherInterval(
                eligible[0].observed_at.date(),
                eligible[-1].observed_at.date(),
            ),
            cutoff_time=cutoff_time,
        )
        critical_failures = tuple(
            result
            for result in quality
            if result.severity == "critical" and result.status == "failed"
        )
        self._quality_repository.save(quality)
        if critical_failures:
            raise ValueError("Live observations failed critical data-quality checks")
        fingerprint = dataset_fingerprint(
            eligible,
            raw_payload_sha256=raw_reference.sha256,
            source_version=raw.source_version,
            provider_units=batch.provider_units,
            conversion_metadata=batch.conversion_metadata,
        )
        curated = self._curated_storage.persist(
            rows=eligible,
            fingerprint=fingerprint,
            source_version=raw.source_version,
            provider_units=batch.provider_units,
            conversion_metadata=batch.conversion_metadata,
        )
        inserted = self._actuals_repository.upsert_hourly(
            eligible,
            raw_payload_uri=raw_reference.uri,
            contract_version=WEATHER_CONTRACT_VERSION,
        )
        return LiveIngestionReport(
            rows_received=len(batch.rows),
            eligible_rows=len(eligible),
            rows_inserted=inserted,
            raw_uri=raw_reference.uri,
            curated_uris=tuple(item.uri for item in curated),
            dataset_fingerprint=fingerprint,
        )
