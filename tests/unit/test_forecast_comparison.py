from datetime import UTC, date, datetime
from uuid import uuid4

from weather_platform.application.forecast_comparison import (
    compare_forecast_with_actuals,
)
from weather_platform.domain.evaluation import ForecastEvaluation
from weather_platform.domain.forecast import (
    ConditionForecast,
    Forecast,
    ModelIdentity,
    TemperatureForecast,
)
from weather_platform.domain.weather import Location, WeatherClass


def _forecast() -> Forecast:
    condition_probabilities = tuple(
        (weather_class, 0.5 if weather_class is WeatherClass.CLOUDY else 0.1)
        for weather_class in WeatherClass
    )
    return Forecast(
        run_id=uuid4(),
        location=Location("moscow", "Moscow", 55.75, 37.62, "Europe/Moscow"),
        issue_time=datetime(2026, 1, 1, 9, tzinfo=UTC),
        cutoff_time=datetime(2026, 1, 1, 8, tzinfo=UTC),
        valid_date=date(2026, 1, 2),
        temperature=TemperatureForecast(-5.0, -2.0, 1.0),
        wind_gust_max_mps=8.0,
        condition=ConditionForecast(
            label=WeatherClass.CLOUDY,
            confidence=0.5,
            probabilities=condition_probabilities,
        ),
        models=(
            ("temperature", ModelIdentity("temperature-model", "3", "temp-run")),
            ("wind-gust", ModelIdentity("wind-model", "2", "wind-run")),
            ("condition", ModelIdentity("condition-model", "4", "condition-run")),
        ),
        feature_contract_version="1",
        feature_dataset_hash="dataset-hash",
    )


def test_comparison_includes_predictions_actuals_errors_and_model_lineage() -> None:
    forecast = _forecast()
    temperature_model = dict(forecast.models)["temperature"]
    evaluation = ForecastEvaluation(
        forecast_run_id=forecast.run_id,
        model=temperature_model,
        valid_date=forecast.valid_date,
        target="temperature_mean",
        actual=-1.0,
        prediction=-2.0,
        error_fields=(("signed_error", -1.0), ("absolute_error", 1.0)),
        evaluated_at=datetime(2026, 1, 3, tzinfo=UTC),
    )

    comparisons = compare_forecast_with_actuals(forecast, (evaluation,))
    by_target = {item.target: item for item in comparisons}

    assert len(comparisons) == 5
    assert by_target["temperature_mean"].prediction == -2.0
    assert by_target["temperature_mean"].actual == -1.0
    assert by_target["temperature_mean"].signed_error == -1.0
    assert by_target["temperature_mean"].absolute_error == 1.0
    assert by_target["temperature_mean"].registered_model == "temperature-model"
    assert by_target["wind_gust_max"].actual is None
    assert by_target["weather_class"].correct is None


def test_condition_comparison_reports_correctness() -> None:
    forecast = _forecast()
    condition_model = dict(forecast.models)["condition"]
    evaluation = ForecastEvaluation(
        forecast_run_id=forecast.run_id,
        model=condition_model,
        valid_date=forecast.valid_date,
        target="weather_class",
        actual=WeatherClass.CLOUDY.value,
        prediction=WeatherClass.CLOUDY.value,
        error_fields=(("correct", 1.0),),
        evaluated_at=datetime(2026, 1, 3, tzinfo=UTC),
    )

    comparison = compare_forecast_with_actuals(forecast, (evaluation,))[-1]

    assert comparison.actual == WeatherClass.CLOUDY.value
    assert comparison.correct
