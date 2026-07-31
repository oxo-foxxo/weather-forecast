from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from weather_platform.application.evaluation import EvaluateForecastService
from weather_platform.domain.evaluation import ForecastEvaluation
from weather_platform.domain.forecast import (
    ConditionForecast,
    Forecast,
    ModelIdentity,
    TemperatureForecast,
    deterministic_forecast_run_id,
)
from weather_platform.domain.weather import DailyActual, Location, WeatherClass


class FakeForecastRepository:
    def __init__(self, forecast: Forecast | None) -> None:
        self._forecast = forecast

    def get(self, *, location_id: str, valid_date: date) -> Forecast | None:
        del location_id
        if self._forecast is None or self._forecast.valid_date != valid_date:
            return None
        return self._forecast

    def latest(self, *, location_id: str) -> Forecast | None:
        del location_id
        return self._forecast

    def save_complete(self, forecast: Forecast, *, git_commit_sha: str) -> Forecast:
        del git_commit_sha
        return forecast


class FakeActuals:
    def __init__(self, actual: DailyActual | None) -> None:
        self._actual = actual

    def upsert_daily(self, rows: tuple[DailyActual, ...]) -> int:
        return len(rows)

    def load_daily(
        self,
        *,
        location_id: str,
        provider: str,
        start_date: date,
        end_date: date,
    ) -> tuple[DailyActual, ...]:
        del location_id, provider
        if self._actual is None or not start_date <= self._actual.valid_date <= end_date:
            return ()
        return (self._actual,)


@dataclass
class FakeEvaluations:
    rows: list[ForecastEvaluation] = field(default_factory=list)

    def save(self, evaluations: tuple[ForecastEvaluation, ...]) -> int:
        self.rows.extend(evaluations)
        return len(evaluations)

    def latest(self, *, location_id: str) -> tuple[ForecastEvaluation, ...]:
        del location_id
        return tuple(self.rows)

    def get(
        self,
        *,
        location_id: str,
        valid_date: date,
    ) -> tuple[ForecastEvaluation, ...]:
        del location_id, valid_date
        return tuple(self.rows)

    def summary(
        self,
        *,
        location_id: str,
        start_date: date,
        end_date: date,
    ) -> dict[str, float]:
        del location_id, start_date, end_date
        return {}


def _forecast_and_actual() -> tuple[Forecast, DailyActual]:
    location = Location("moscow", "Moscow", 55.7, 37.6, "Europe/Moscow")
    issue = datetime(2026, 7, 29, 15, 30, tzinfo=UTC)
    valid_date = date(2026, 7, 30)
    identity = ModelIdentity("model", "1", "run")
    forecast = Forecast(
        run_id=deterministic_forecast_run_id(
            location_id=location.id,
            cutoff_time=issue,
            valid_date=valid_date,
        ),
        location=location,
        issue_time=issue,
        cutoff_time=issue,
        valid_date=valid_date,
        temperature=TemperatureForecast(10.0, 15.0, 20.0),
        wind_gust_max_mps=8.0,
        condition=ConditionForecast(
            WeatherClass.RAIN,
            0.7,
            tuple(
                (
                    weather_class,
                    0.7 if weather_class is WeatherClass.RAIN else 0.3 / (len(WeatherClass) - 1),
                )
                for weather_class in WeatherClass
            ),
        ),
        models=(
            ("temperature", identity),
            ("wind-gust", identity),
            ("condition", identity),
        ),
        feature_contract_version="1",
        feature_dataset_hash="f" * 64,
    )
    actual = DailyActual(
        location_id=location.id,
        valid_date=valid_date,
        temperature_min=9.0,
        temperature_mean=14.0,
        temperature_max=21.0,
        wind_gust_max=10.0,
        weather_class=WeatherClass.RAIN,
        provider="open_meteo",
        source_version="v1",
    )
    return forecast, actual


def test_forecast_evaluation_persists_all_five_targets() -> None:
    forecast, actual = _forecast_and_actual()
    repository = FakeEvaluations()

    rows = EvaluateForecastService(
        forecasts=FakeForecastRepository(forecast),
        actuals=FakeActuals(actual),
        evaluations=repository,
    ).run(
        location_id=forecast.location.id,
        provider="open_meteo",
        valid_date=forecast.valid_date,
    )

    assert len(rows) == 5
    assert {row.target for row in rows} == {
        "temperature_min",
        "temperature_mean",
        "temperature_max",
        "wind_gust_max",
        "weather_class",
    }
    assert dict(rows[-1].error_fields)["correct"] == 1.0


def test_range_evaluation_skips_dates_without_forecasts() -> None:
    forecast, actual = _forecast_and_actual()
    missing_date = forecast.valid_date - timedelta(days=1)
    repository = FakeEvaluations()

    report = EvaluateForecastService(
        forecasts=FakeForecastRepository(forecast),
        actuals=FakeActuals(actual),
        evaluations=repository,
    ).run_range(
        location_id=forecast.location.id,
        provider="open_meteo",
        start_date=missing_date,
        end_date=forecast.valid_date,
    )

    assert report.evaluation_rows == 5
    assert report.evaluated_dates == (forecast.valid_date,)
    assert report.missing_forecast_dates == (missing_date,)
    assert report.missing_actual_dates == ()


def test_range_evaluation_reports_missing_actuals() -> None:
    forecast, _ = _forecast_and_actual()

    report = EvaluateForecastService(
        forecasts=FakeForecastRepository(forecast),
        actuals=FakeActuals(None),
        evaluations=FakeEvaluations(),
    ).run_range(
        location_id=forecast.location.id,
        provider="open_meteo",
        start_date=forecast.valid_date,
        end_date=forecast.valid_date,
    )

    assert report.evaluation_rows == 0
    assert report.evaluated_dates == ()
    assert report.missing_forecast_dates == ()
    assert report.missing_actual_dates == (forecast.valid_date,)
