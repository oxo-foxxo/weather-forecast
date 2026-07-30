from __future__ import annotations

from datetime import date
from typing import Protocol

from weather_platform.domain.forecast import Forecast


class ForecastRepository(Protocol):
    def save_complete(self, forecast: Forecast, *, git_commit_sha: str) -> Forecast: ...

    def latest(self, *, location_id: str) -> Forecast | None: ...

    def get(self, *, location_id: str, valid_date: date) -> Forecast | None: ...
