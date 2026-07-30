from datetime import UTC, date, datetime
from hashlib import sha256

from weather_platform.application.ports.object_storage import ObjectReference
from weather_platform.features.contract import FeatureVector
from weather_platform.infrastructure.object_storage.features import S3FeatureSnapshotStorage


class MemoryStorage:
    def __init__(self) -> None:
        self.payload: bytes | None = None
        self.key: str | None = None

    def put_if_absent(
        self,
        *,
        bucket: str,
        key: str,
        payload: bytes,
        content_type: str,
        metadata: dict[str, str],
    ) -> ObjectReference:
        assert bucket == "weather-features"
        assert content_type == "application/vnd.apache.parquet"
        assert metadata["feature-contract"] == "1"
        self.payload = payload
        self.key = key
        return ObjectReference(bucket, key, f"s3://{bucket}/{key}", sha256(payload).hexdigest())


def test_persists_versioned_feature_snapshot_as_parquet() -> None:
    storage = MemoryStorage()
    vector = FeatureVector(
        contract_version="1",
        cutoff_time=datetime(2026, 1, 10, 15, 30, tzinfo=UTC),
        feature_timestamp=datetime(2026, 1, 10, 15, tzinfo=UTC),
        valid_date=date(2026, 1, 11),
        values=(("temperature_2m_latest", 2.5), ("season", "winter")),
    )
    reference = S3FeatureSnapshotStorage(
        storage,
        bucket="weather-features",
    ).persist(vector=vector, fingerprint="abc123")
    assert reference.uri.endswith("dataset.parquet")
    assert storage.key is not None and "feature_contract=v1" in storage.key
    assert storage.payload is not None
    assert storage.payload[:4] == b"PAR1"
    assert storage.payload[-4:] == b"PAR1"
