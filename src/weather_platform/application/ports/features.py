from __future__ import annotations

from datetime import date, datetime
from typing import Protocol

from weather_platform.application.feature_snapshot import FeatureSnapshotReport
from weather_platform.domain.weather import Location


class FeatureSnapshotBuilder(Protocol):
    def run(
        self,
        *,
        location: Location,
        provider: str,
        cutoff_time: datetime,
        valid_date: date,
    ) -> FeatureSnapshotReport: ...
