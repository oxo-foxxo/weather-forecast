from __future__ import annotations

from dataclasses import dataclass

from weather_platform.domain.evaluation import ForecastEvaluation
from weather_platform.domain.forecast import Forecast


@dataclass(frozen=True, slots=True)
class ForecastTargetComparison:
    target: str
    prediction: float | str
    actual: float | str | None
    signed_error: float | None
    absolute_error: float | None
    correct: bool | None
    registered_model: str
    model_version: str
    mlflow_run_id: str


def compare_forecast_with_actuals(
    forecast: Forecast,
    evaluations: tuple[ForecastEvaluation, ...],
) -> tuple[ForecastTargetComparison, ...]:
    evaluation_by_target = {item.target: item for item in evaluations}
    identities = dict(forecast.models)
    predictions: tuple[tuple[str, float | str, str], ...] = (
        ("temperature_min", forecast.temperature.minimum, "temperature"),
        ("temperature_mean", forecast.temperature.mean, "temperature"),
        ("temperature_max", forecast.temperature.maximum, "temperature"),
        ("wind_gust_max", forecast.wind_gust_max_mps, "wind-gust"),
        ("weather_class", forecast.condition.label.value, "condition"),
    )
    rows = []
    for target, prediction, target_group in predictions:
        identity = identities[target_group]
        evaluation = evaluation_by_target.get(target)
        error_fields = dict(evaluation.error_fields) if evaluation is not None else {}
        rows.append(
            ForecastTargetComparison(
                target=target,
                prediction=prediction,
                actual=evaluation.actual if evaluation is not None else None,
                signed_error=error_fields.get("signed_error"),
                absolute_error=error_fields.get("absolute_error"),
                correct=(bool(error_fields["correct"]) if "correct" in error_fields else None),
                registered_model=identity.name,
                model_version=identity.version,
                mlflow_run_id=identity.run_id,
            )
        )
    return tuple(rows)
