from __future__ import annotations

from hashlib import sha256

import boto3
from botocore.client import BaseClient
from botocore.exceptions import ClientError

from weather_platform.application.ports.object_storage import ObjectReference
from weather_platform.config.settings import ObjectStorageSettings


class ImmutableObjectCollision(RuntimeError):
    pass


class S3ImmutableObjectStorage:
    def __init__(
        self,
        settings: ObjectStorageSettings,
        *,
        client: BaseClient | None = None,
    ) -> None:
        self._client = client or boto3.client(
            "s3",
            endpoint_url=settings.endpoint_url,
            region_name=settings.region,
            aws_access_key_id=settings.access_key,
            aws_secret_access_key=settings.secret_key.get_secret_value(),
            use_ssl=settings.secure,
        )

    def put_if_absent(
        self,
        *,
        bucket: str,
        key: str,
        payload: bytes,
        content_type: str,
        metadata: dict[str, str],
    ) -> ObjectReference:
        digest = sha256(payload).hexdigest()
        object_metadata = {**metadata, "sha256": digest}
        try:
            self._client.put_object(
                Bucket=bucket,
                Key=key,
                Body=payload,
                ContentType=content_type,
                Metadata=object_metadata,
                IfNoneMatch="*",
            )
        except ClientError as exc:
            error_code = str(exc.response.get("Error", {}).get("Code", ""))
            if error_code not in {"PreconditionFailed", "412"}:
                raise
            existing = self._client.head_object(Bucket=bucket, Key=key)
            existing_digest = existing.get("Metadata", {}).get("sha256")
            if existing_digest != digest:
                raise ImmutableObjectCollision(
                    f"Immutable object already exists with different content: s3://{bucket}/{key}"
                ) from exc
        return ObjectReference(
            bucket=bucket,
            key=key,
            uri=f"s3://{bucket}/{key}",
            sha256=digest,
        )
