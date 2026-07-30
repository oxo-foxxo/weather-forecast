from __future__ import annotations

import json
from collections import defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

from weather_platform.application.ports.object_storage import (
    ImmutableObjectStorage,
    ObjectReference,
)
from weather_platform.domain.weather import WEATHER_CONTRACT_VERSION, HourlyWeather


class S3CuratedWeatherStorage:
    def __init__(self, storage: ImmutableObjectStorage, *, bucket: str) -> None:
        self._storage = storage
        self._bucket = bucket

    def persist(
        self,
        *,
        rows: tuple[HourlyWeather, ...],
        fingerprint: str,
        source_version: str,
        provider_units: tuple[tuple[str, str], ...],
        conversion_metadata: tuple[tuple[str, str], ...],
    ) -> tuple[ObjectReference, ...]:
        partitions: dict[tuple[int, int], list[HourlyWeather]] = defaultdict(list)
        for row in rows:
            partitions[(row.observed_at.year, row.observed_at.month)].append(row)
        references: list[ObjectReference] = []
        for (year, month), partition_rows in sorted(partitions.items()):
            key = (
                f"entity=hourly_weather/year={year:04d}/month={month:02d}/"
                f"part-{fingerprint}.parquet"
            )
            references.append(
                self._storage.put_if_absent(
                    bucket=self._bucket,
                    key=key,
                    payload=_to_parquet(tuple(partition_rows)),
                    content_type="application/vnd.apache.parquet",
                    metadata={
                        "dataset-fingerprint": fingerprint,
                        "contract-version": WEATHER_CONTRACT_VERSION,
                        "source-version": source_version,
                        "provider-units": json.dumps(dict(provider_units), sort_keys=True),
                        "unit-conversions": json.dumps(dict(conversion_metadata), sort_keys=True),
                    },
                )
            )
        return tuple(references)


def _to_parquet(rows: tuple[HourlyWeather, ...]) -> bytes:
    table = pa.Table.from_pylist(
        [
            {
                "location_id": row.location_id,
                "observed_at": row.observed_at,
                "provider": row.provider,
                "temperature_2m": row.temperature_2m,
                "apparent_temperature": row.apparent_temperature,
                "relative_humidity_2m": row.relative_humidity_2m,
                "dew_point_2m": row.dew_point_2m,
                "precipitation": row.precipitation,
                "rain": row.rain,
                "snowfall": row.snowfall,
                "cloud_cover": row.cloud_cover,
                "pressure_msl": row.pressure_msl,
                "surface_pressure": row.surface_pressure,
                "wind_speed_10m": row.wind_speed_10m,
                "wind_direction_10m": row.wind_direction_10m,
                "wind_gusts_10m": row.wind_gusts_10m,
                "visibility": row.visibility,
                "weather_code": row.weather_code,
                "shortwave_radiation": row.shortwave_radiation,
                "is_day": row.is_day,
                "source_version": row.source_version,
            }
            for row in rows
        ]
    )
    output = pa.BufferOutputStream()
    pq.write_table(table, output, compression="zstd")
    return bytes(output.getvalue())
