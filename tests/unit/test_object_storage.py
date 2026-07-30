from __future__ import annotations

from hashlib import sha256
from typing import cast

import pytest
from botocore.client import BaseClient
from botocore.exceptions import ClientError

from weather_platform.config.settings import ObjectStorageSettings
from weather_platform.infrastructure.object_storage.s3 import (
    ImmutableObjectCollision,
    S3ImmutableObjectStorage,
)


class FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], tuple[bytes, dict[str, str]]] = {}

    def put_object(self, **parameters: object) -> None:
        bucket = str(parameters["Bucket"])
        key = str(parameters["Key"])
        object_key = (bucket, key)
        if object_key in self.objects:
            raise ClientError(
                {"Error": {"Code": "PreconditionFailed", "Message": "exists"}},
                "PutObject",
            )
        self.objects[object_key] = (
            cast(bytes, parameters["Body"]),
            cast(dict[str, str], parameters["Metadata"]),
        )

    def head_object(self, **parameters: object) -> dict[str, object]:
        _, metadata = self.objects[(str(parameters["Bucket"]), str(parameters["Key"]))]
        return {"Metadata": metadata}


def _storage(client: FakeS3Client) -> S3ImmutableObjectStorage:
    fixture_credential = "".join(("test", "-credential"))
    settings = ObjectStorageSettings(
        endpoint_url="http://minio:9000",
        region="us-east-1",
        access_key="test",
        secret_key=fixture_credential,
        buckets=("weather-raw",),
    )
    return S3ImmutableObjectStorage(settings, client=cast(BaseClient, client))


def test_immutable_put_is_idempotent_for_identical_content() -> None:
    client = FakeS3Client()
    storage = _storage(client)
    first = storage.put_if_absent(
        bucket="weather-raw",
        key="request/response.json",
        payload=b"same",
        content_type="application/json",
        metadata={},
    )
    second = storage.put_if_absent(
        bucket="weather-raw",
        key="request/response.json",
        payload=b"same",
        content_type="application/json",
        metadata={},
    )
    assert first == second
    assert first.sha256 == sha256(b"same").hexdigest()


def test_immutable_put_rejects_different_content() -> None:
    client = FakeS3Client()
    storage = _storage(client)
    storage.put_if_absent(
        bucket="weather-raw",
        key="request/response.json",
        payload=b"first",
        content_type="application/json",
        metadata={},
    )
    with pytest.raises(ImmutableObjectCollision):
        storage.put_if_absent(
            bucket="weather-raw",
            key="request/response.json",
            payload=b"changed",
            content_type="application/json",
            metadata={},
        )
