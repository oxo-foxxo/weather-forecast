from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from math import log

from weather_platform.application.ports.evaluation_repository import EvaluationRepository
from weather_platform.application.ports.forecast_repository import ForecastRepository
from weather_platform.application.ports.weather_repository import DailyActualsRepository
from weather_platform.domain.evaluation import ForecastEvaluation


class ActualsNotAvailable(RuntimeError):
    pass


class ForecastNotAvailable(RuntimeError):
    pass


@dataclass(frozen=True)
class EvaluationRangeReport:
    start_date: date
    end_date: date
    evaluation_rows: int
    evaluated_dates: tuple[date, ...]
    missing_forecast_dates: tuple[date, ...]
    missing_actual_dates: tuple[date, ...]


class EvaluateForecastService:
    def __init__(
        self,
        *,
        forecasts: ForecastRepository,
        actuals: DailyActualsRepository,
        evaluations: EvaluationRepository,
    ) -> None:
        self._forecasts = forecasts
        self._actuals = actuals
        self._evaluations = evaluations

    def run(
        self,
        *,
        location_id: str,
        provider: str,
        valid_date: date,
    ) -> tuple[ForecastEvaluation, ...]:
        forecast = self._forecasts.get(
            location_id=location_id,
            valid_date=valid_date,
        )
        if forecast is None:
            raise ForecastNotAvailable(f"Issued forecast is absent for {valid_date}")
        actual_rows = self._actuals.load_daily(
            location_id=location_id,
            provider=provider,
            start_date=valid_date,
            end_date=valid_date,
        )
        if len(actual_rows) != 1:
            raise ActualsNotAvailable(f"Complete reference actual is absent for {valid_date}")
        actual = actual_rows[0]
        identities = dict(forecast.models)
        evaluated_at = datetime.now(UTC)
        values = (
            (
                identities["temperature"],
                "temperature_min",
                actual.temperature_min,
                forecast.temperature.minimum,
            ),
            (
                identities["temperature"],
                "temperature_mean",
                actual.temperature_mean,
                forecast.temperature.mean,
            ),
            (
                identities["temperature"],
                "temperature_max",
                actual.temperature_max,
                forecast.temperature.maximum,
            ),
            (
                identities["wind-gust"],
                "wind_gust_max",
                actual.wind_gust_max,
                forecast.wind_gust_max_mps,
            ),
        )
        evaluations = [
            ForecastEvaluation(
                forecast_run_id=forecast.run_id,
                model=model,
                valid_date=valid_date,
                target=target,
                actual=actual_value,
                prediction=prediction,
                error_fields=(
                    ("absolute_error", abs(prediction - actual_value)),
                    ("squared_error", (prediction - actual_value) ** 2),
                    ("signed_error", prediction - actual_value),
                ),
                evaluated_at=evaluated_at,
            )
            for model, target, actual_value, prediction in values
        ]
        probabilities = dict(forecast.condition.probabilities)
        actual_probability = max(probabilities[actual.weather_class], 1e-15)
        evaluations.append(
            ForecastEvaluation(
                forecast_run_id=forecast.run_id,
                model=identities["condition"],
                valid_date=valid_date,
                target="weather_class",
                actual=actual.weather_class.value,
                prediction=forecast.condition.label.value,
                error_fields=(
                    (
                        "correct",
                        float(forecast.condition.label is actual.weather_class),
                    ),
                    ("log_loss", -log(actual_probability)),
                ),
                evaluated_at=evaluated_at,
            )
        )
        result = tuple(evaluations)
        self._evaluations.save(result)
        return result

    def run_range(
        self,
        *,
        location_id: str,
        provider: str,
        start_date: date,
        end_date: date,
    ) -> EvaluationRangeReport:
        if end_date < start_date:
            raise ValueError("Evaluation end date precedes start date")
        evaluation_rows = 0
        evaluated_dates: list[date] = []
        missing_forecast_dates: list[date] = []
        missing_actual_dates: list[date] = []
        current = start_date
        while current <= end_date:
            try:
                evaluation_rows += len(
                    self.run(
                        location_id=location_id,
                        provider=provider,
                        valid_date=current,
                    )
                )
                evaluated_dates.append(current)
            except ForecastNotAvailable:
                missing_forecast_dates.append(current)
            except ActualsNotAvailable:
                missing_actual_dates.append(current)
            current += timedelta(days=1)
        return EvaluationRangeReport(
            start_date=start_date,
            end_date=end_date,
            evaluation_rows=evaluation_rows,
            evaluated_dates=tuple(evaluated_dates),
            missing_forecast_dates=tuple(missing_forecast_dates),
            missing_actual_dates=tuple(missing_actual_dates),
        )
