from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo


@dataclass(frozen=True, slots=True)
class ForecastBoundary:
    issue_time: datetime
    cutoff_time: datetime
    valid_date: date


def resolve_forecast_boundary(
    now: datetime,
    *,
    timezone: str,
    issue_hour: int,
    issue_minute: int,
) -> ForecastBoundary:
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("Current timestamp must be timezone-aware")
    local_zone = ZoneInfo(timezone)
    local_now = now.astimezone(local_zone)
    scheduled_local = datetime.combine(
        local_now.date(),
        time(issue_hour, issue_minute),
        tzinfo=local_zone,
    )
    issue_local = max(local_now, scheduled_local)
    return ForecastBoundary(
        issue_time=issue_local.astimezone(UTC),
        cutoff_time=issue_local.astimezone(UTC),
        valid_date=issue_local.date() + timedelta(days=1),
    )


def last_complete_local_day(as_of: date, *, timezone: str) -> date:
    ZoneInfo(timezone)
    return as_of - timedelta(days=1)
