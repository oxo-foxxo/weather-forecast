from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest

from weather_platform.domain.temporal import last_complete_local_day, resolve_forecast_boundary


def test_resolves_next_moscow_calendar_day() -> None:
    boundary = resolve_forecast_boundary(
        datetime(2026, 7, 29, 18, 30, tzinfo=ZoneInfo("Europe/Moscow")),
        timezone="Europe/Moscow",
        issue_hour=18,
        issue_minute=30,
    )
    assert boundary.issue_time == datetime(2026, 7, 29, 15, 30, tzinfo=UTC)
    assert boundary.valid_date == date(2026, 7, 30)


def test_rejects_naive_issue_time() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        resolve_forecast_boundary(
            datetime(2026, 7, 29, 18, 30),
            timezone="Europe/Moscow",
            issue_hour=18,
            issue_minute=30,
        )


def test_last_complete_day_excludes_current_day() -> None:
    assert last_complete_local_day(
        date(2026, 7, 29),
        timezone="Europe/Moscow",
    ) == date(2026, 7, 28)
