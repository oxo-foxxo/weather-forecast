from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from typing import cast

import pytest

from weather_platform.application.external_benchmark import FetchExternalBenchmarkService
from weather_platform.application.ports.benchmark_repository import IssuedBenchmarkForecast
from weather_platform.application.ports.object_storage import ObjectReference
from weather_platform.application.ports.weather_sources import RawWeatherResponse
from weather_platform.domain.weather import Location
from weather_platform.infrastructure.weather_sources.open_meteo_contract import (
    OpenMeteoResponseNormalizer,
)


class FixtureExternalSource:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def fetch(self, request: object) -> RawWeatherResponse:
        del request
        return RawWeatherResponse(
            provider="open_meteo",
            dataset="external_forecast",
            source_version="best_match",
            fetched_at=datetime(2025, 12, 31, 15, tzinfo=UTC),
            request_url="https://api.open-meteo.com/v1/forecast",
            request_parameters=(("forecast_days", "2"),),
            payload=self.payload,
        )


class MemoryStorage:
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
        return ObjectReference(bucket, key, f"s3://{bucket}/{key}", sha256(payload).hexdigest())


class MemoryBenchmarkRepository:
    def __init__(self) -> None:
        self.forecasts: tuple[IssuedBenchmarkForecast, ...] = ()
        self.raw_payload_uri = ""

    def save_analyst_forecasts(self, *args: object, **kwargs: object) -> int:
        del args, kwargs
        return 0

    def save_external_forecasts(
        self,
        forecasts: tuple[IssuedBenchmarkForecast, ...],
        *,
        raw_payload_uri: str,
    ) -> int:
        self.forecasts = forecasts
        self.raw_payload_uri = raw_payload_uri
        return len(forecasts)


def _two_day_payload(payload: dict[str, object]) -> bytes:
    hourly = cast(dict[str, list[object]], payload["hourly"])
    timestamps = [
        (datetime(2025, 12, 31) + timedelta(hours=offset)).strftime("%Y-%m-%dT%H:%M")
        for offset in range(48)
    ]
    expanded: dict[str, list[object]] = {"time": cast(list[object], timestamps)}
    for name, values in hourly.items():
        if name != "time":
            expanded[name] = list(values) * 2
    document = dict(payload)
    document["hourly"] = expanded
    return json.dumps(document).encode()


def test_external_benchmark_persists_five_daily_targets(
    open_meteo_payload: dict[str, object],
) -> None:
    repository = MemoryBenchmarkRepository()
    service = FetchExternalBenchmarkService(
        source=FixtureExternalSource(_two_day_payload(open_meteo_payload)),
        normalizer=OpenMeteoResponseNormalizer(),
        object_storage=MemoryStorage(),
        repository=repository,
        raw_bucket="weather-raw",
    )
    result = service.run(
        location=Location("moscow", "Moscow", 55.7558, 37.6173, "Europe/Moscow"),
        issue_time=datetime(2025, 12, 31, 15, tzinfo=UTC),
        valid_date=date(2026, 1, 1),
    )

    assert result.rows_inserted == 5
    assert result.raw_payload_uri.startswith("s3://weather-raw/")
    assert {forecast.target for forecast in repository.forecasts} == {
        "temperature_min",
        "temperature_mean",
        "temperature_max",
        "wind_gust_max",
        "weather_class",
    }
    assert {forecast.lead_time_hours for forecast in repository.forecasts} == {6}
    assert repository.raw_payload_uri == result.raw_payload_uri


def test_external_benchmark_rejects_naive_issue_time(
    open_meteo_payload: dict[str, object],
) -> None:
    service = FetchExternalBenchmarkService(
        source=FixtureExternalSource(_two_day_payload(open_meteo_payload)),
        normalizer=OpenMeteoResponseNormalizer(),
        object_storage=MemoryStorage(),
        repository=MemoryBenchmarkRepository(),
        raw_bucket="weather-raw",
    )

    with pytest.raises(ValueError, match="timezone-aware"):
        service.run(
            location=Location("moscow", "Moscow", 55.7558, 37.6173, "Europe/Moscow"),
            issue_time=datetime(2025, 12, 31, 15),
            valid_date=date(2026, 1, 1),
        )
