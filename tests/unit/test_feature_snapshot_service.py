from datetime import UTC, date, datetime, timedelta
from hashlib import sha256

import pytest
from tests.factories import hourly_weather_series

from weather_platform.application.feature_snapshot import BuildFeatureSnapshotService
from weather_platform.application.ports.object_storage import ObjectReference
from weather_platform.domain.weather import HourlyWeather, Location
from weather_platform.features.contract import FeatureContract, FeatureVector


class HourlyReader:
    def __init__(self, rows: tuple[HourlyWeather, ...]) -> None:
        self.rows = rows
        self.boundaries: tuple[datetime, datetime] | None = None

    def load_hourly(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
    ) -> tuple[HourlyWeather, ...]:
        del location_id, provider, contract_version
        self.boundaries = (start, end_exclusive)
        return self.rows


class FeatureStorage:
    def __init__(self) -> None:
        self.vector: FeatureVector | None = None

    def persist(
        self,
        *,
        vector: FeatureVector,
        fingerprint: str,
    ) -> ObjectReference:
        self.vector = vector
        return ObjectReference(
            "weather-features",
            f"{fingerprint}.parquet",
            f"s3://weather-features/{fingerprint}.parquet",
            sha256(fingerprint.encode()).hexdigest(),
        )


def _service(rows: tuple[HourlyWeather, ...]) -> tuple[BuildFeatureSnapshotService, HourlyReader]:
    reader = HourlyReader(rows)
    service = BuildFeatureSnapshotService(
        hourly_reader=reader,
        storage=FeatureStorage(),
        contract=FeatureContract(
            version="1",
            lags_hours=(1, 24),
            rolling_windows_hours=(6, 24),
            categorical_windows_hours=(24,),
            minimum_history_hours=25,
        ),
    )
    return service, reader


def test_builds_and_persists_feature_snapshot() -> None:
    cutoff = datetime(2026, 1, 10, 15, 30, tzinfo=UTC)
    anchor = cutoff.replace(minute=0)
    service, reader = _service(hourly_weather_series(anchor - timedelta(hours=24), 25))
    report = service.run(
        location=Location(
            "moscow",
            "Moscow",
            55.7558,
            37.6173,
            "Europe/Moscow",
        ),
        provider="open_meteo",
        cutoff_time=cutoff,
        valid_date=date(2026, 1, 11),
    )
    assert report.object_reference.uri.startswith("s3://weather-features/")
    assert report.fingerprint
    assert reader.boundaries == (
        cutoff - timedelta(hours=26),
        cutoff + timedelta(microseconds=1),
    )


def test_rejects_naive_cutoff_before_reading_data() -> None:
    service, reader = _service(())
    with pytest.raises(ValueError, match="timezone-aware"):
        service.run(
            location=Location(
                "moscow",
                "Moscow",
                55.7558,
                37.6173,
                "Europe/Moscow",
            ),
            provider="open_meteo",
            cutoff_time=datetime(2026, 1, 10, 15, 30),
            valid_date=date(2026, 1, 11),
        )
    assert reader.boundaries is None
