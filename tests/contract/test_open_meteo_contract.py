from __future__ import annotations

import json
from copy import deepcopy
from datetime import UTC, date, datetime
from typing import cast

import httpx
import pytest
import respx

from weather_platform.application.data_contract import DataContractViolation
from weather_platform.application.ports.weather_sources import (
    HistoricalWeatherRequest,
    RawWeatherResponse,
)
from weather_platform.config import load_settings
from weather_platform.domain.weather import Location, WeatherInterval
from weather_platform.infrastructure.weather_sources.open_meteo import (
    OpenMeteoHistoricalSource,
    WeatherSourceUnavailable,
)
from weather_platform.infrastructure.weather_sources.open_meteo_contract import (
    normalize_open_meteo_response,
)


def _raw(payload: bytes) -> RawWeatherResponse:
    return RawWeatherResponse(
        provider="open_meteo",
        dataset="historical_hourly",
        source_version="best_match",
        fetched_at=datetime(2026, 1, 2, tzinfo=UTC),
        request_url="https://archive-api.open-meteo.com/v1/archive",
        request_parameters=(),
        payload=payload,
    )


def _request() -> HistoricalWeatherRequest:
    return HistoricalWeatherRequest(
        location=Location(
            id="moscow",
            name="Moscow",
            latitude=55.7558,
            longitude=37.6173,
            timezone="Europe/Moscow",
        ),
        start_date=date(2026, 1, 1),
        end_date=date(2026, 1, 1),
        model="best_match",
    )


def test_normalizes_expected_response(open_meteo_payload: dict[str, object]) -> None:
    batch = normalize_open_meteo_response(
        _raw(json.dumps(open_meteo_payload).encode()),
        location_id="moscow",
        interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 1)),
    )
    assert len(batch.rows) == 24
    assert batch.rows[0].observed_at == datetime(2026, 1, 1, tzinfo=UTC)
    assert batch.rows[0].wind_speed_10m == 5.0


def test_rejects_missing_field(open_meteo_payload: dict[str, object]) -> None:
    payload = deepcopy(open_meteo_payload)
    hourly = cast(dict[str, list[object]], payload["hourly"])
    del hourly["temperature_2m"]
    with pytest.raises(DataContractViolation, match="schema"):
        normalize_open_meteo_response(
            _raw(json.dumps(payload).encode()),
            location_id="moscow",
            interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 1)),
        )


def test_rejects_wrong_units(open_meteo_payload: dict[str, object]) -> None:
    payload = deepcopy(open_meteo_payload)
    units = cast(dict[str, str], payload["hourly_units"])
    units["wind_speed_10m"] = "km/h"
    with pytest.raises(DataContractViolation, match="units"):
        normalize_open_meteo_response(
            _raw(json.dumps(payload).encode()),
            location_id="moscow",
            interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 1)),
        )


def test_accepts_provider_unavailable_visibility(
    open_meteo_payload: dict[str, object],
) -> None:
    payload = deepcopy(open_meteo_payload)
    units = cast(dict[str, str], payload["hourly_units"])
    hourly = cast(dict[str, list[object]], payload["hourly"])
    units["visibility"] = "undefined"
    hourly["visibility"] = [None] * 24

    batch = normalize_open_meteo_response(
        _raw(json.dumps(payload).encode()),
        location_id="moscow",
        interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 1)),
    )

    assert all(row.visibility is None for row in batch.rows)


def test_rejects_unknown_weather_code(open_meteo_payload: dict[str, object]) -> None:
    payload = deepcopy(open_meteo_payload)
    hourly = cast(dict[str, list[object]], payload["hourly"])
    hourly["weather_code"][4] = 777
    with pytest.raises(DataContractViolation, match="unknown_weather_code"):
        normalize_open_meteo_response(
            _raw(json.dumps(payload).encode()),
            location_id="moscow",
            interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 1)),
        )


def test_rejects_partial_response(open_meteo_payload: dict[str, object]) -> None:
    payload = deepcopy(open_meteo_payload)
    hourly = cast(dict[str, list[object]], payload["hourly"])
    for values in hourly.values():
        values.pop()
    with pytest.raises(DataContractViolation, match="interval_coverage"):
        normalize_open_meteo_response(
            _raw(json.dumps(payload).encode()),
            location_id="moscow",
            interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 1)),
        )


def test_rejects_malformed_json() -> None:
    with pytest.raises(DataContractViolation, match="malformed_json"):
        normalize_open_meteo_response(
            _raw(b"{not-json"),
            location_id="moscow",
            interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 1)),
        )


def test_rejects_empty_response() -> None:
    with pytest.raises(DataContractViolation, match="malformed_json"):
        normalize_open_meteo_response(
            _raw(b""),
            location_id="moscow",
            interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 1)),
        )


@respx.mock
def test_historical_adapter_sends_explicit_units(
    monkeypatch: pytest.MonkeyPatch,
    open_meteo_payload: dict[str, object],
) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    settings = load_settings().weather_sources
    route = respx.get(settings.historical_base_url).mock(
        return_value=httpx.Response(200, json=open_meteo_payload)
    )
    response = OpenMeteoHistoricalSource(settings).fetch(_request())
    assert response.dataset == "historical_hourly"
    request = route.calls.last.request
    assert request.url.params["wind_speed_unit"] == "ms"
    assert request.url.params["timezone"] == "GMT"
    assert "temperature_2m" in request.url.params["hourly"]


@pytest.mark.parametrize("status_code", [429, 500])
@respx.mock
def test_historical_adapter_rejects_retryable_http_errors(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    settings = load_settings().weather_sources
    respx.get(settings.historical_base_url).mock(
        return_value=httpx.Response(status_code, json={"error": True})
    )
    with pytest.raises(WeatherSourceUnavailable):
        OpenMeteoHistoricalSource(settings).fetch(_request())


@respx.mock
def test_historical_adapter_handles_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    settings = load_settings().weather_sources
    respx.get(settings.historical_base_url).mock(side_effect=httpx.ReadTimeout("timeout"))
    with pytest.raises(WeatherSourceUnavailable):
        OpenMeteoHistoricalSource(settings).fetch(_request())
