from __future__ import annotations

import json
from datetime import datetime
from hashlib import sha256

from weather_platform.domain.weather import WEATHER_CONTRACT_VERSION, HourlyWeather


def request_fingerprint(
    request_url: str,
    request_parameters: tuple[tuple[str, str], ...],
    payload_sha256: str,
) -> str:
    manifest = {
        "request_url": request_url,
        "request_parameters": request_parameters,
        "payload_sha256": payload_sha256,
    }
    return sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dataset_fingerprint(
    rows: tuple[HourlyWeather, ...],
    *,
    raw_payload_sha256: str,
    source_version: str,
    provider_units: tuple[tuple[str, str], ...],
    conversion_metadata: tuple[tuple[str, str], ...],
) -> str:
    manifest = {
        "contract_version": WEATHER_CONTRACT_VERSION,
        "source_version": source_version,
        "raw_payload_sha256": raw_payload_sha256,
        "provider_units": provider_units,
        "conversion_metadata": conversion_metadata,
        "row_count": len(rows),
        "first_timestamp": rows[0].observed_at.isoformat() if rows else None,
        "last_timestamp": rows[-1].observed_at.isoformat() if rows else None,
    }
    return sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def raw_object_key(
    *,
    provider: str,
    dataset: str,
    fetched_at: datetime,
    request_id: str,
) -> str:
    return (
        f"provider={provider}/dataset={dataset}/"
        f"ingestion_date={fetched_at.date().isoformat()}/"
        f"request_id={request_id}/response.json"
    )
