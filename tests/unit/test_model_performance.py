import pytest

from weather_platform.application.model_performance import compare_primary_metric
from weather_platform.modeling.types import TargetGroup


def test_error_metric_improvement_is_reduction_from_baseline() -> None:
    comparison = compare_primary_metric(
        TargetGroup.TEMPERATURE,
        holdout_metrics={"temperature_score": 3.0},
        baseline_metrics={"temperature_score": 6.0},
    )

    assert comparison.name == "temperature_score"
    assert comparison.absolute_change == -3.0
    assert comparison.relative_improvement_percent == 50.0
    assert not comparison.higher_is_better


def test_accuracy_metric_improvement_is_increase_from_baseline() -> None:
    comparison = compare_primary_metric(
        TargetGroup.CONDITION,
        holdout_metrics={"balanced_accuracy": 0.4},
        baseline_metrics={"balanced_accuracy": 0.25},
    )

    assert comparison.absolute_change == pytest.approx(0.15)
    assert comparison.relative_improvement_percent == pytest.approx(60.0)
    assert comparison.higher_is_better


def test_zero_baseline_has_defined_relative_improvement() -> None:
    comparison = compare_primary_metric(
        TargetGroup.WIND_GUST,
        holdout_metrics={"mae": 1.0},
        baseline_metrics={"mae": 0.0},
    )

    assert comparison.relative_improvement_percent == 0.0
