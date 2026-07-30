from weather_platform.infrastructure.object_storage.curated import S3CuratedWeatherStorage
from weather_platform.infrastructure.object_storage.features import S3FeatureSnapshotStorage
from weather_platform.infrastructure.object_storage.s3 import S3ImmutableObjectStorage

__all__ = [
    "S3CuratedWeatherStorage",
    "S3FeatureSnapshotStorage",
    "S3ImmutableObjectStorage",
]
