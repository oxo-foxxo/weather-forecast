from __future__ import annotations

import json
from datetime import UTC, datetime, time, timedelta
from itertools import pairwise

from pydantic import BaseModel, ConfigDict, ValidationError

from weather_platform.application.data_contract import DataContractViolation
from weather_platform.application.ports.weather_sources import (
    NormalizedWeatherBatch,
    RawWeatherResponse,
)
from weather_platform.domain.weather import (
    WMO_WEATHER_CLASS,
    HourlyWeather,
    WeatherInterval,
)

Numeric = float | int | None


class OpenMeteoHourlyPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time: list[str]
    temperature_2m: list[Numeric]
    apparent_temperature: list[Numeric]
    relative_humidity_2m: list[Numeric]
    dew_point_2m: list[Numeric]
    precipitation: list[Numeric]
    rain: list[Numeric]
    snowfall: list[Numeric]
    cloud_cover: list[Numeric]
    pressure_msl: list[Numeric]
    surface_pressure: list[Numeric]
    wind_speed_10m: list[Numeric]
    wind_direction_10m: list[Numeric]
    wind_gusts_10m: list[Numeric]
    visibility: list[Numeric]
    weather_code: list[int | None]
    shortwave_radiation: list[Numeric]
    is_day: list[int | None]


class OpenMeteoHourlyUnits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time: str
    temperature_2m: str
    apparent_temperature: str
    relative_humidity_2m: str
    dew_point_2m: str
    precipitation: str
    rain: str
    snowfall: str
    cloud_cover: str
    pressure_msl: str
    surface_pressure: str
    wind_speed_10m: str
    wind_direction_10m: str
    wind_gusts_10m: str
    visibility: str
    weather_code: str
    shortwave_radiation: str
    is_day: str


class OpenMeteoPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    latitude: float
    longitude: float
    generationtime_ms: float
    utc_offset_seconds: int
    timezone: str
    timezone_abbreviation: str
    elevation: float
    hourly_units: OpenMeteoHourlyUnits
    hourly: OpenMeteoHourlyPayload


EXPECTED_UNITS: dict[str, frozenset[str]] = {
    "time": frozenset({"iso8601"}),
    "temperature_2m": frozenset({"°C"}),
    "apparent_temperature": frozenset({"°C"}),
    "relative_humidity_2m": frozenset({"%"}),
    "dew_point_2m": frozenset({"°C"}),
    "precipitation": frozenset({"mm"}),
    "rain": frozenset({"mm"}),
    "snowfall": frozenset({"cm"}),
    "cloud_cover": frozenset({"%"}),
    "pressure_msl": frozenset({"hPa"}),
    "surface_pressure": frozenset({"hPa"}),
    "wind_speed_10m": frozenset({"m/s"}),
    "wind_direction_10m": frozenset({"°"}),
    "wind_gusts_10m": frozenset({"m/s"}),
    "visibility": frozenset({"m", "undefined"}),
    "weather_code": frozenset({"wmo code"}),
    "shortwave_radiation": frozenset({"W/m²"}),
    "is_day": frozenset({""}),
}


def normalize_open_meteo_response(
    raw: RawWeatherResponse,
    *,
    location_id: str,
    interval: WeatherInterval,
) -> NormalizedWeatherBatch:
    payload = _parse_payload(raw.payload)
    _validate_timezone(payload)
    units = payload.hourly_units.model_dump()
    _validate_units(units)
    hourly = payload.hourly
    _validate_optional_visibility(units["visibility"], hourly.visibility)
    values = hourly.model_dump()
    _validate_lengths(values, interval.expected_hours)
    timestamps = _parse_timestamps(hourly.time)
    _validate_timeline(timestamps, interval)
    rows = tuple(
        _build_row(
            index,
            timestamp,
            hourly,
            location_id=location_id,
            provider=raw.provider,
            source_version=raw.source_version,
        )
        for index, timestamp in enumerate(timestamps)
    )
    return NormalizedWeatherBatch(
        rows=rows,
        provider_units=tuple(sorted((key, str(value)) for key, value in units.items())),
        conversion_metadata=(
            ("temperature", "provider_celsius_to_celsius"),
            ("wind", "provider_mps_to_mps"),
            ("precipitation", "provider_mm_to_mm"),
            ("snowfall", "provider_cm_to_mm"),
            ("pressure", "provider_hpa_to_hpa"),
            ("visibility", "provider_m_to_m_or_unavailable"),
        ),
    )


class OpenMeteoResponseNormalizer:
    def normalize(
        self,
        raw: RawWeatherResponse,
        *,
        location_id: str,
        interval: WeatherInterval,
    ) -> NormalizedWeatherBatch:
        return normalize_open_meteo_response(
            raw,
            location_id=location_id,
            interval=interval,
        )


def _parse_payload(payload: bytes) -> OpenMeteoPayload:
    try:
        decoded = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DataContractViolation("malformed_json", "Response is not valid JSON") from exc
    try:
        return OpenMeteoPayload.model_validate(decoded)
    except ValidationError as exc:
        raise DataContractViolation("schema", str(exc)) from exc


def _validate_timezone(payload: OpenMeteoPayload) -> None:
    if payload.utc_offset_seconds != 0 or payload.timezone not in {"GMT", "UTC"}:
        raise DataContractViolation(
            "timezone",
            "Open-Meteo response must use GMT/UTC with zero offset",
        )


def _validate_units(units: dict[str, str]) -> None:
    for variable, accepted in EXPECTED_UNITS.items():
        observed = units.get(variable)
        if observed not in accepted:
            raise DataContractViolation(
                "units",
                f"{variable} has unit {observed!r}; expected one of {sorted(accepted)!r}",
            )


def _validate_optional_visibility(unit: str, values: list[Numeric]) -> None:
    if unit == "undefined" and any(value is not None for value in values):
        raise DataContractViolation(
            "visibility",
            "Visibility values cannot be present when the provider unit is undefined",
        )


def _validate_lengths(values: dict[str, list[object]], expected_hours: int) -> None:
    lengths = {name: len(items) for name, items in values.items()}
    if set(lengths.values()) != {expected_hours}:
        raise DataContractViolation(
            "interval_coverage",
            f"Expected {expected_hours} hourly values for every field, observed {lengths}",
        )


def _parse_timestamps(values: list[str]) -> tuple[datetime, ...]:
    timestamps: list[datetime] = []
    for value in values:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise DataContractViolation("timestamp", f"Invalid ISO8601 timestamp: {value}") from exc
        parsed = parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
        timestamps.append(parsed)
    return tuple(timestamps)


def _validate_timeline(timestamps: tuple[datetime, ...], interval: WeatherInterval) -> None:
    expected_start = datetime.combine(interval.start_date, time.min, tzinfo=UTC)
    expected_end = datetime.combine(interval.end_date, time(23), tzinfo=UTC)
    if not timestamps or timestamps[0] != expected_start or timestamps[-1] != expected_end:
        raise DataContractViolation(
            "interval_boundaries",
            f"Expected {expected_start.isoformat()} through {expected_end.isoformat()}",
        )
    if any(current - previous != timedelta(hours=1) for previous, current in pairwise(timestamps)):
        raise DataContractViolation("chronology", "Hourly timestamps must be unique and contiguous")


def _number(values: list[Numeric], index: int, name: str) -> float:
    value = values[index]
    if value is None:
        raise DataContractViolation("missing_value", f"{name}[{index}] is null")
    return float(value)


def _optional_number(values: list[Numeric], index: int) -> float | None:
    value = values[index]
    return float(value) if value is not None else None


def _build_row(
    index: int,
    timestamp: datetime,
    hourly: OpenMeteoHourlyPayload,
    *,
    location_id: str,
    provider: str,
    source_version: str,
) -> HourlyWeather:
    weather_code = hourly.weather_code[index]
    is_day = hourly.is_day[index]
    if weather_code is None or weather_code not in WMO_WEATHER_CLASS:
        raise DataContractViolation("unknown_weather_code", f"Unsupported WMO code: {weather_code}")
    if is_day not in {0, 1}:
        raise DataContractViolation("is_day", f"is_day must be 0 or 1, observed {is_day}")
    row = HourlyWeather(
        location_id=location_id,
        observed_at=timestamp,
        provider=provider,
        temperature_2m=_number(hourly.temperature_2m, index, "temperature_2m"),
        apparent_temperature=_number(hourly.apparent_temperature, index, "apparent_temperature"),
        relative_humidity_2m=_number(hourly.relative_humidity_2m, index, "relative_humidity_2m"),
        dew_point_2m=_number(hourly.dew_point_2m, index, "dew_point_2m"),
        precipitation=_number(hourly.precipitation, index, "precipitation"),
        rain=_number(hourly.rain, index, "rain"),
        snowfall=_number(hourly.snowfall, index, "snowfall") * 10,
        cloud_cover=_number(hourly.cloud_cover, index, "cloud_cover"),
        pressure_msl=_number(hourly.pressure_msl, index, "pressure_msl"),
        surface_pressure=_number(hourly.surface_pressure, index, "surface_pressure"),
        wind_speed_10m=_number(hourly.wind_speed_10m, index, "wind_speed_10m"),
        wind_direction_10m=_number(hourly.wind_direction_10m, index, "wind_direction_10m"),
        wind_gusts_10m=_number(hourly.wind_gusts_10m, index, "wind_gusts_10m"),
        visibility=_optional_number(hourly.visibility, index),
        weather_code=weather_code,
        shortwave_radiation=_number(hourly.shortwave_radiation, index, "shortwave_radiation"),
        is_day=bool(is_day),
        source_version=source_version,
    )
    _validate_physical_ranges(row)
    return row


def _validate_physical_ranges(row: HourlyWeather) -> None:
    ranges = {
        "temperature_2m": (-100, 70, row.temperature_2m),
        "apparent_temperature": (-120, 90, row.apparent_temperature),
        "relative_humidity_2m": (0, 100, row.relative_humidity_2m),
        "dew_point_2m": (-110, 70, row.dew_point_2m),
        "precipitation": (0, 500, row.precipitation),
        "rain": (0, 500, row.rain),
        "snowfall": (0, 100, row.snowfall),
        "cloud_cover": (0, 100, row.cloud_cover),
        "pressure_msl": (800, 1100, row.pressure_msl),
        "surface_pressure": (700, 1100, row.surface_pressure),
        "wind_speed_10m": (0, 120, row.wind_speed_10m),
        "wind_direction_10m": (0, 360, row.wind_direction_10m),
        "wind_gusts_10m": (0, 150, row.wind_gusts_10m),
        "shortwave_radiation": (0, 1500, row.shortwave_radiation),
    }
    for name, (minimum, maximum, observed) in ranges.items():
        if not minimum <= observed <= maximum:
            raise DataContractViolation(
                "physical_range",
                f"{name}={observed} is outside [{minimum}, {maximum}]",
            )
    if row.visibility is not None and not 0 <= row.visibility <= 200_000:
        raise DataContractViolation(
            "physical_range",
            f"visibility={row.visibility} is outside [0, 200000]",
        )
