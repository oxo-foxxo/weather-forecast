from datetime import UTC, date, datetime

from tests.factories import hourly_weather_series

from weather_platform.application.daily_targets import BuildDailyTargetsService
from weather_platform.domain.weather import DailyActual, HourlyWeather, WeatherInterval


class HourlyReader:
    def __init__(self) -> None:
        self.boundaries: tuple[datetime, datetime] | None = None

    def load_hourly(
        self,
        *,
        location_id: str,
        provider: str,
        contract_version: str,
        start: datetime,
        end_exclusive: datetime,
    ) -> tuple[HourlyWeather, ...]:
        assert location_id == "moscow"
        assert provider == "open_meteo"
        assert contract_version == "1"
        self.boundaries = (start, end_exclusive)
        return hourly_weather_series(start, 24)


class DailyRepository:
    def __init__(self) -> None:
        self.rows: tuple[DailyActual, ...] = ()

    def upsert_daily(self, rows: tuple[DailyActual, ...]) -> int:
        self.rows = rows
        return len(rows)

    def load_daily(
        self,
        *,
        location_id: str,
        provider: str,
        start_date: date,
        end_date: date,
    ) -> tuple[DailyActual, ...]:
        del location_id, provider, start_date, end_date
        return self.rows


def test_service_reads_exact_moscow_calendar_boundaries() -> None:
    reader = HourlyReader()
    repository = DailyRepository()
    report = BuildDailyTargetsService(
        hourly_reader=reader,
        daily_repository=repository,
    ).run(
        location_id="moscow",
        timezone="Europe/Moscow",
        provider="open_meteo",
        interval=WeatherInterval(date(2026, 1, 15), date(2026, 1, 15)),
    )
    assert reader.boundaries == (
        datetime(2026, 1, 14, 21, tzinfo=UTC),
        datetime(2026, 1, 15, 21, tzinfo=UTC),
    )
    assert report.days_processed == 1
    assert report.rows_persisted == 1
    assert repository.rows[0].valid_date == date(2026, 1, 15)
