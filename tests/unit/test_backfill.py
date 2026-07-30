from __future__ import annotations

import json
from datetime import UTC, date, datetime
from hashlib import sha256

from weather_platform.application.backfill import (
    HistoricalBackfillService,
    provider_interval_for_local_dates,
    split_interval,
)
from weather_platform.application.ports.object_storage import ObjectReference
from weather_platform.application.ports.weather_sources import RawWeatherResponse
from weather_platform.domain.data_quality import QualityResult
from weather_platform.domain.weather import HourlyWeather, Location, WeatherInterval
from weather_platform.infrastructure.object_storage.curated import S3CuratedWeatherStorage
from weather_platform.infrastructure.weather_sources.open_meteo_contract import (
    OpenMeteoResponseNormalizer,
)


class MemoryStorage:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_if_absent(
        self,
        *,
        bucket: str,
        key: str,
        payload: bytes,
        content_type: str,
        metadata: dict[str, str],
    ) -> ObjectReference:
        del content_type, metadata
        self.objects.setdefault((bucket, key), payload)
        digest = sha256(payload).hexdigest()
        return ObjectReference(bucket, key, f"s3://{bucket}/{key}", digest)


class MemoryActualsRepository:
    def __init__(self) -> None:
        self.complete = False
        self.rows: tuple[HourlyWeather, ...] = ()

    def has_complete_interval(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
        expected_hours: int,
    ) -> bool:
        del location_id, provider, contract_version, start, end_exclusive, expected_hours
        return self.complete

    def upsert_hourly(
        self,
        rows: tuple[HourlyWeather, ...],
        *,
        raw_payload_uri: str,
        contract_version: str,
    ) -> int:
        del raw_payload_uri, contract_version
        self.rows = rows
        self.complete = True
        return len(rows)


class MemoryQualityRepository:
    def __init__(self) -> None:
        self.results: list[QualityResult] = []

    def save(self, results: tuple[QualityResult, ...]) -> None:
        self.results.extend(results)


class FixtureSource:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload
        self.calls = 0

    def fetch(self, request: object) -> RawWeatherResponse:
        del request
        self.calls += 1
        return RawWeatherResponse(
            provider="open_meteo",
            dataset="historical_hourly",
            source_version="best_match",
            fetched_at=datetime(2026, 1, 2, tzinfo=UTC),
            request_url="https://archive-api.open-meteo.com/v1/archive",
            request_parameters=(("start_date", "2026-01-01"),),
            payload=json.dumps(self.payload).encode(),
        )


def test_split_interval_uses_inclusive_chunks() -> None:
    chunks = split_interval(
        WeatherInterval(date(2026, 1, 1), date(2026, 1, 10)),
        4,
    )
    assert chunks == (
        WeatherInterval(date(2026, 1, 1), date(2026, 1, 4)),
        WeatherInterval(date(2026, 1, 5), date(2026, 1, 8)),
        WeatherInterval(date(2026, 1, 9), date(2026, 1, 10)),
    )


def test_provider_interval_covers_moscow_local_day_boundaries() -> None:
    assert provider_interval_for_local_dates(
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 2),
        timezone="Europe/Moscow",
    ) == WeatherInterval(date(2025, 12, 31), date(2026, 1, 2))


def test_backfill_is_idempotent(open_meteo_payload: dict[str, object]) -> None:
    source = FixtureSource(open_meteo_payload)
    storage = MemoryStorage()
    actuals = MemoryActualsRepository()
    quality = MemoryQualityRepository()
    service = HistoricalBackfillService(
        source=source,
        normalizer=OpenMeteoResponseNormalizer(),
        object_storage=storage,
        curated_storage=S3CuratedWeatherStorage(storage, bucket="weather-curated"),
        actuals_repository=actuals,
        quality_repository=quality,
        raw_bucket="weather-raw",
        chunk_days=90,
        model="best_match",
    )
    location = Location("moscow", "Moscow", 55.7558, 37.6173, "UTC")
    first = service.run(
        location=location,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 1),
    )
    second = service.run(
        location=location,
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 1),
    )
    assert first.rows_inserted == 24
    assert second.chunks_skipped == 1
    assert source.calls == 1
    assert len(actuals.rows) == 24
    assert quality.results
    assert any(result.check == "units" and result.status == "passed" for result in quality.results)
