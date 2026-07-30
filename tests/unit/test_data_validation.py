from datetime import UTC, date, datetime

from weather_platform.application.data_validation import validate_persisted_interval
from weather_platform.domain.weather import WeatherInterval


class CountRepository:
    def __init__(self, count: int) -> None:
        self.count = count

    def interval_count(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
    ) -> int:
        assert location_id == "moscow"
        assert provider == "open_meteo"
        assert contract_version == "1"
        assert start.tzinfo is UTC
        assert end_exclusive.tzinfo is UTC
        return self.count


def test_persisted_interval_is_complete_with_every_hour() -> None:
    report = validate_persisted_interval(
        CountRepository(48),
        location_id="moscow",
        provider="open_meteo",
        interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 2)),
    )
    assert report.complete
    assert report.expected_hours == 48


def test_persisted_interval_detects_missing_hours() -> None:
    report = validate_persisted_interval(
        CountRepository(47),
        location_id="moscow",
        provider="open_meteo",
        interval=WeatherInterval(date(2026, 1, 1), date(2026, 1, 2)),
    )
    assert not report.complete
