from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from zoneinfo import ZoneInfo

import structlog

from weather_platform.application.data_contract import DataContractViolation
from weather_platform.application.data_quality import evaluate_hourly_batch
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
    HistoricalWeatherRequest,
    HistoricalWeatherSource,
    WeatherResponseNormalizer,
)
from weather_platform.domain.data_quality import (
    QualityResult,
    QualitySeverity,
    QualityStatus,
)
from weather_platform.domain.weather import (
    WEATHER_CONTRACT_VERSION,
    Location,
    WeatherInterval,
)

logger = structlog.get_logger()


@dataclass(frozen=True, slots=True)
class BackfillReport:
    start_date: date
    end_date: date
    chunks_total: int
    chunks_skipped: int
    rows_received: int
    rows_inserted: int
    raw_uris: tuple[str, ...]
    curated_uris: tuple[str, ...]
    dataset_fingerprints: tuple[str, ...]


class HistoricalBackfillService:
    def __init__(
        self,
        *,
        source: HistoricalWeatherSource,
        normalizer: WeatherResponseNormalizer,
        object_storage: ImmutableObjectStorage,
        curated_storage: CuratedWeatherStorage,
        actuals_repository: WeatherActualsRepository,
        quality_repository: DataQualityRepository,
        raw_bucket: str,
        chunk_days: int,
        model: str,
    ) -> None:
        self._source = source
        self._normalizer = normalizer
        self._object_storage = object_storage
        self._curated_storage = curated_storage
        self._actuals_repository = actuals_repository
        self._quality_repository = quality_repository
        self._raw_bucket = raw_bucket
        self._chunk_days = chunk_days
        self._model = model

    def run(
        self,
        *,
        location: Location,
        start_date: date,
        end_date: date,
        force_recompute: bool = False,
    ) -> BackfillReport:
        interval = provider_interval_for_local_dates(
            start_date=start_date,
            end_date=end_date,
            timezone=location.timezone,
        )
        chunks = split_interval(interval, self._chunk_days)
        chunks_skipped = 0
        rows_received = 0
        rows_inserted = 0
        raw_uris: list[str] = []
        curated_uris: list[str] = []
        fingerprints: list[str] = []
        for chunk in chunks:
            chunk_start = datetime.combine(chunk.start_date, time.min, tzinfo=UTC)
            chunk_end_exclusive = datetime.combine(
                chunk.end_date + timedelta(days=1),
                time.min,
                tzinfo=UTC,
            )
            if not force_recompute and self._actuals_repository.has_complete_interval(
                location_id=location.id,
                provider="open_meteo",
                contract_version=WEATHER_CONTRACT_VERSION,
                start=chunk_start,
                end_exclusive=chunk_end_exclusive,
                expected_hours=chunk.expected_hours,
            ):
                chunks_skipped += 1
                continue
            raw = self._source.fetch(
                HistoricalWeatherRequest(
                    location=location,
                    start_date=chunk.start_date,
                    end_date=chunk.end_date,
                    model=self._model,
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
            raw_uris.append(raw_reference.uri)
            try:
                batch = self._normalizer.normalize(
                    raw,
                    location_id=location.id,
                    interval=chunk,
                )
            except DataContractViolation as exc:
                self._quality_repository.save(
                    (
                        QualityResult(
                            dataset=raw.dataset,
                            check=exc.check,
                            severity=QualitySeverity.CRITICAL,
                            status=QualityStatus.FAILED,
                            observed_value=None,
                            threshold=None,
                            interval_start=chunk_start,
                            interval_end=chunk_end_exclusive - timedelta(hours=1),
                            details=(
                                ("detail", exc.detail),
                                ("raw_payload_uri", raw_reference.uri),
                            ),
                        ),
                    )
                )
                raise
            quality_results = (
                QualityResult(
                    dataset=raw.dataset,
                    check="units",
                    severity=QualitySeverity.CRITICAL,
                    status=QualityStatus.PASSED,
                    observed_value=None,
                    threshold=None,
                    interval_start=chunk_start,
                    interval_end=chunk_end_exclusive - timedelta(hours=1),
                    details=(("source_version", raw.source_version),),
                ),
                *evaluate_hourly_batch(batch.rows, chunk),
            )
            self._quality_repository.save(quality_results)
            fingerprint = dataset_fingerprint(
                batch.rows,
                raw_payload_sha256=raw_reference.sha256,
                source_version=raw.source_version,
                provider_units=batch.provider_units,
                conversion_metadata=batch.conversion_metadata,
            )
            curated_references = self._curated_storage.persist(
                rows=batch.rows,
                fingerprint=fingerprint,
                source_version=raw.source_version,
                provider_units=batch.provider_units,
                conversion_metadata=batch.conversion_metadata,
            )
            inserted = self._actuals_repository.upsert_hourly(
                batch.rows,
                raw_payload_uri=raw_reference.uri,
                contract_version=WEATHER_CONTRACT_VERSION,
            )
            rows_received += len(batch.rows)
            rows_inserted += inserted
            curated_uris.extend(reference.uri for reference in curated_references)
            fingerprints.append(fingerprint)
            logger.info(
                "historical_backfill_chunk_completed",
                location_id=location.id,
                interval_start=chunk.start_date,
                interval_end=chunk.end_date,
                rows_received=len(batch.rows),
                rows_inserted=inserted,
                dataset_fingerprint=fingerprint,
            )
        return BackfillReport(
            start_date=start_date,
            end_date=end_date,
            chunks_total=len(chunks),
            chunks_skipped=chunks_skipped,
            rows_received=rows_received,
            rows_inserted=rows_inserted,
            raw_uris=tuple(raw_uris),
            curated_uris=tuple(curated_uris),
            dataset_fingerprints=tuple(fingerprints),
        )


def split_interval(interval: WeatherInterval, chunk_days: int) -> tuple[WeatherInterval, ...]:
    if chunk_days < 1:
        raise ValueError("chunk_days must be positive")
    chunks: list[WeatherInterval] = []
    current = interval.start_date
    while current <= interval.end_date:
        chunk_end = min(current + timedelta(days=chunk_days - 1), interval.end_date)
        chunks.append(WeatherInterval(current, chunk_end))
        current = chunk_end + timedelta(days=1)
    return tuple(chunks)


def provider_interval_for_local_dates(
    *,
    start_date: date,
    end_date: date,
    timezone: str,
) -> WeatherInterval:
    logical_interval = WeatherInterval(start_date, end_date)
    zone = ZoneInfo(timezone)
    utc_start = datetime.combine(logical_interval.start_date, time.min, tzinfo=zone).astimezone(UTC)
    utc_end_exclusive = datetime.combine(
        logical_interval.end_date + timedelta(days=1),
        time.min,
        tzinfo=zone,
    ).astimezone(UTC)
    return WeatherInterval(
        utc_start.date(),
        (utc_end_exclusive - timedelta(microseconds=1)).date(),
    )
