from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from zoneinfo import ZoneInfo

from weather_platform.application.dataset_artifacts import raw_object_key, request_fingerprint
from weather_platform.application.ports.benchmark_repository import (
    BenchmarkRepository,
    IssuedBenchmarkForecast,
)
from weather_platform.application.ports.object_storage import ImmutableObjectStorage
from weather_platform.application.ports.weather_sources import (
    ExternalForecastRequest,
    ExternalForecastSource,
    WeatherResponseNormalizer,
)
from weather_platform.domain.targets import aggregate_daily_actual
from weather_platform.domain.weather import Location, WeatherInterval


@dataclass(frozen=True, slots=True)
class ExternalBenchmarkResult:
    valid_date: date
    rows_inserted: int
    raw_payload_uri: str


class FetchExternalBenchmarkService:
    def __init__(
        self,
        *,
        source: ExternalForecastSource,
        normalizer: WeatherResponseNormalizer,
        object_storage: ImmutableObjectStorage,
        repository: BenchmarkRepository,
        raw_bucket: str,
        provider_model: str | None = None,
    ) -> None:
        self._source = source
        self._normalizer = normalizer
        self._object_storage = object_storage
        self._repository = repository
        self._raw_bucket = raw_bucket
        self._provider_model = provider_model

    def run(
        self,
        *,
        location: Location,
        issue_time: datetime,
        valid_date: date,
    ) -> ExternalBenchmarkResult:
        if issue_time.tzinfo is None or issue_time.utcoffset() is None:
            raise ValueError("Benchmark issue time must be timezone-aware")
        raw = self._source.fetch(
            ExternalForecastRequest(
                location=location,
                issue_time=issue_time,
                valid_date=valid_date,
                provider_model=self._provider_model,
            )
        )
        payload_digest = sha256(raw.payload).hexdigest()
        request_id = request_fingerprint(
            raw.request_url,
            raw.request_parameters,
            payload_digest,
        )
        reference = self._object_storage.put_if_absent(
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
            interval=WeatherInterval(valid_date - timedelta(days=1), valid_date),
        )
        daily = aggregate_daily_actual(
            batch.rows,
            valid_date=valid_date,
            timezone=location.timezone,
        )
        valid_start = datetime.combine(valid_date, time.min, ZoneInfo(location.timezone))
        lead_time_hours = max(0, int((valid_start - issue_time).total_seconds() // 3600))

        def issued(target: str, prediction: float | str) -> IssuedBenchmarkForecast:
            return IssuedBenchmarkForecast(
                location_id=location.id,
                provider=raw.provider,
                provider_model=raw.source_version,
                issue_time=issue_time,
                valid_date=valid_date,
                lead_time_hours=lead_time_hours,
                target=target,
                prediction=prediction,
                probabilities=None,
            )

        forecasts = (
            issued("temperature_min", daily.temperature_min),
            issued("temperature_mean", daily.temperature_mean),
            issued("temperature_max", daily.temperature_max),
            issued("wind_gust_max", daily.wind_gust_max),
            issued("weather_class", daily.weather_class.value),
        )
        inserted = self._repository.save_external_forecasts(
            forecasts,
            raw_payload_uri=reference.uri,
        )
        return ExternalBenchmarkResult(valid_date, inserted, reference.uri)
