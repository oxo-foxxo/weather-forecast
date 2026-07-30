from __future__ import annotations

import numpy as np
import pytest

from weather_platform.modeling.evaluation.metrics import (
    classification_metrics,
    forecast_skill,
    regression_metrics,
    temperature_metrics,
)


def test_regression_and_temperature_metrics() -> None:
    actual = np.asarray([[0.0, 5.0, 10.0], [2.0, 7.0, 12.0]])
    predicted = actual + 1.0

    metrics = temperature_metrics(actual, predicted, weights=(0.25, 0.5, 0.25))

    assert metrics.score == pytest.approx(1.0)
    assert metrics.mean.bias == pytest.approx(1.0)
    assert regression_metrics(actual[:, 0], predicted[:, 0]).rmse == pytest.approx(1.0)


def test_classification_metrics_and_probability_validation() -> None:
    labels = ("clear", "rain")
    actual = np.asarray(["clear", "rain"])
    predicted = np.asarray(["clear", "rain"])
    probabilities = np.asarray([[0.9, 0.1], [0.1, 0.9]])

    metrics = classification_metrics(
        actual,
        predicted,
        probabilities,
        labels=labels,
    )

    assert metrics.macro_f1 == pytest.approx(1.0)
    assert metrics.confusion_matrix == ((1, 0), (0, 1))
    with pytest.raises(ValueError, match="sum to one"):
        classification_metrics(actual, predicted, probabilities * 0.5, labels=labels)


def test_forecast_skill_rejects_zero_benchmark() -> None:
    assert forecast_skill(2.0, 4.0) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="positive"):
        forecast_skill(1.0, 0.0)
