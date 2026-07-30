from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from weather_platform.application.ports.weather_sources import (
    ExternalForecastRequest,
    HistoricalWeatherRequest,
    LiveWeatherRequest,
    RawWeatherResponse,
)
from weather_platform.config.settings import WeatherSourcesSettings
from weather_platform.domain.weather import WEATHER_VARIABLES

PROVIDER_NAME = "open_meteo"


class WeatherSourceError(RuntimeError):
    pass


class WeatherSourceUnavailable(WeatherSourceError):
    pass


class WeatherSourceResponseError(WeatherSourceError):
    pass


class OpenMeteoClient:
    def __init__(
        self,
        settings: WeatherSourcesSettings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._client = client or httpx.Client(timeout=settings.timeout_seconds)

    def fetch(
        self,
        *,
        url: str,
        dataset: str,
        source_version: str,
        parameters: dict[str, str | float | int],
    ) -> RawWeatherResponse:
        retryer = Retrying(
            stop=stop_after_attempt(self._settings.max_attempts),
            wait=wait_exponential(
                multiplier=self._settings.backoff_min_seconds,
                max=self._settings.backoff_max_seconds,
            ),
            retry=retry_if_exception_type(WeatherSourceUnavailable),
            reraise=True,
        )
        return retryer(
            self._fetch_once,
            url=url,
            dataset=dataset,
            source_version=source_version,
            parameters=parameters,
        )

    def _fetch_once(
        self,
        *,
        url: str,
        dataset: str,
        source_version: str,
        parameters: dict[str, str | float | int],
    ) -> RawWeatherResponse:
        try:
            response = self._client.get(url, params=parameters)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise WeatherSourceUnavailable(
                f"Open-Meteo request failed: {type(exc).__name__}"
            ) from exc
        if response.status_code == 429 or response.status_code >= 500:
            raise WeatherSourceUnavailable(
                f"Open-Meteo is temporarily unavailable: HTTP {response.status_code}"
            )
        if response.is_error:
            raise WeatherSourceResponseError(
                f"Open-Meteo rejected the request: HTTP {response.status_code}"
            )
        request_parameters = tuple(sorted((key, str(value)) for key, value in parameters.items()))
        return RawWeatherResponse(
            provider=PROVIDER_NAME,
            dataset=dataset,
            source_version=source_version,
            fetched_at=datetime.now(UTC),
            request_url=url,
            request_parameters=request_parameters,
            payload=response.content,
        )


class OpenMeteoHistoricalSource:
    def __init__(
        self,
        settings: WeatherSourcesSettings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._client = OpenMeteoClient(settings, client=client)

    def fetch(self, request: HistoricalWeatherRequest) -> RawWeatherResponse:
        parameters = _base_parameters(request.location.latitude, request.location.longitude)
        parameters.update(
            {
                "start_date": request.start_date.isoformat(),
                "end_date": request.end_date.isoformat(),
            }
        )
        if request.model != "best_match":
            parameters["models"] = request.model
        return self._client.fetch(
            url=self._settings.historical_base_url,
            dataset="historical_hourly",
            source_version=request.model,
            parameters=parameters,
        )


class OpenMeteoLiveSource:
    def __init__(
        self,
        settings: WeatherSourcesSettings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._client = OpenMeteoClient(settings, client=client)

    def fetch(self, request: LiveWeatherRequest) -> RawWeatherResponse:
        parameters = _base_parameters(request.location.latitude, request.location.longitude)
        parameters.update(
            {
                "start_date": request.start_date.isoformat(),
                "end_date": request.end_date.isoformat(),
            }
        )
        return self._client.fetch(
            url=self._settings.live_base_url,
            dataset="live_hourly",
            source_version="best_match",
            parameters=parameters,
        )


class OpenMeteoExternalForecastSource:
    def __init__(
        self,
        settings: WeatherSourcesSettings,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._settings = settings
        self._client = OpenMeteoClient(settings, client=client)

    def fetch(self, request: ExternalForecastRequest) -> RawWeatherResponse:
        parameters = _base_parameters(request.location.latitude, request.location.longitude)
        parameters.update(
            {
                "start_date": (request.valid_date - timedelta(days=1)).isoformat(),
                "end_date": request.valid_date.isoformat(),
            }
        )
        if request.provider_model is not None:
            parameters["models"] = request.provider_model
        return self._client.fetch(
            url=self._settings.live_base_url,
            dataset="external_forecast_hourly",
            source_version=request.provider_model or "best_match",
            parameters=parameters,
        )


def _base_parameters(latitude: float, longitude: float) -> dict[str, str | float | int]:
    return {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": ",".join(variable.value for variable in WEATHER_VARIABLES),
        "temperature_unit": "celsius",
        "wind_speed_unit": "ms",
        "precipitation_unit": "mm",
        "timezone": "GMT",
        "timeformat": "iso8601",
    }
