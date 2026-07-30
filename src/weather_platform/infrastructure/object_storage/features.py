from __future__ import annotations

from datetime import timedelta

import pyarrow as pa
import pyarrow.parquet as pq

from weather_platform.application.ports.object_storage import (
    ImmutableObjectStorage,
    ObjectReference,
)
from weather_platform.features.contract import FeatureVector


class S3FeatureSnapshotStorage:
    def __init__(self, storage: ImmutableObjectStorage, *, bucket: str) -> None:
        self._storage = storage
        self._bucket = bucket

    def persist(
        self,
        *,
        vector: FeatureVector,
        fingerprint: str,
    ) -> ObjectReference:
        cutoff_date = vector.valid_date - timedelta(days=1)
        key = (
            f"feature_contract=v{vector.contract_version}/"
            f"cutoff_date={cutoff_date.isoformat()}/"
            f"dataset_fingerprint={fingerprint}/dataset.parquet"
        )
        record: dict[str, float | int | str] = {
            "cutoff_time": vector.cutoff_time.isoformat(),
            "feature_timestamp": vector.feature_timestamp.isoformat(),
            "valid_date": vector.valid_date.isoformat(),
            "feature_contract_version": vector.contract_version,
            **vector.as_dict(),
        }
        table = pa.Table.from_pylist([record])
        output = pa.BufferOutputStream()
        pq.write_table(table, output, compression="zstd")
        return self._storage.put_if_absent(
            bucket=self._bucket,
            key=key,
            payload=bytes(output.getvalue()),
            content_type="application/vnd.apache.parquet",
            metadata={
                "dataset-fingerprint": fingerprint,
                "feature-contract": vector.contract_version,
                "feature-timestamp": vector.feature_timestamp.isoformat(),
                "valid-date": vector.valid_date.isoformat(),
            },
        )
