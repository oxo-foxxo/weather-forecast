from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_recall_fscore_support,
)


@dataclass(frozen=True, slots=True)
class RegressionMetrics:
    mae: float
    rmse: float
    median_absolute_error: float
    bias: float
    upper_quantile_mae: float | None = None

    def as_dict(self, prefix: str = "") -> dict[str, float]:
        metrics = {
            f"{prefix}mae": self.mae,
            f"{prefix}rmse": self.rmse,
            f"{prefix}median_absolute_error": self.median_absolute_error,
            f"{prefix}bias": self.bias,
        }
        if self.upper_quantile_mae is not None:
            metrics[f"{prefix}upper_quantile_mae"] = self.upper_quantile_mae
        return metrics


@dataclass(frozen=True, slots=True)
class TemperatureMetrics:
    minimum: RegressionMetrics
    mean: RegressionMetrics
    maximum: RegressionMetrics
    score: float

    def as_dict(self) -> dict[str, float]:
        return {
            **self.minimum.as_dict("minimum_"),
            **self.mean.as_dict("mean_"),
            **self.maximum.as_dict("maximum_"),
            "temperature_score": self.score,
        }


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    accuracy: float
    balanced_accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    log_loss: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: tuple[tuple[int, ...], ...]

    def as_dict(self) -> dict[str, float]:
        return {
            "accuracy": self.accuracy,
            "balanced_accuracy": self.balanced_accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "log_loss": self.log_loss,
        }


def _validated_vectors(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.shape != predicted_values.shape or actual_values.size == 0:
        raise ValueError("Actual and predicted arrays must have the same non-empty shape")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Metrics require finite values")
    return actual_values, predicted_values


def regression_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    upper_actual_quantile: float | None = None,
) -> RegressionMetrics:
    actual_values, predicted_values = _validated_vectors(actual, predicted)
    upper_mae: float | None = None
    if upper_actual_quantile is not None:
        if not 0 < upper_actual_quantile < 1:
            raise ValueError("Upper quantile must be between zero and one")
        threshold = float(np.quantile(actual_values, upper_actual_quantile))
        selected = actual_values >= threshold
        upper_mae = float(mean_absolute_error(actual_values[selected], predicted_values[selected]))
    return RegressionMetrics(
        mae=float(mean_absolute_error(actual_values, predicted_values)),
        rmse=float(mean_squared_error(actual_values, predicted_values) ** 0.5),
        median_absolute_error=float(median_absolute_error(actual_values, predicted_values)),
        bias=float(np.mean(predicted_values - actual_values)),
        upper_quantile_mae=upper_mae,
    )


def temperature_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    *,
    weights: tuple[float, float, float],
) -> TemperatureMetrics:
    actual_values, predicted_values = _validated_vectors(actual, predicted)
    if actual_values.ndim != 2 or actual_values.shape[1] != 3:
        raise ValueError("Temperature metrics require three target columns")
    if any(weight < 0 for weight in weights) or not np.isclose(sum(weights), 1.0):
        raise ValueError("Temperature metric weights must be non-negative and sum to one")
    minimum = regression_metrics(actual_values[:, 0], predicted_values[:, 0])
    mean = regression_metrics(actual_values[:, 1], predicted_values[:, 1])
    maximum = regression_metrics(actual_values[:, 2], predicted_values[:, 2])
    score = weights[0] * minimum.mae + weights[1] * mean.mae + weights[2] * maximum.mae
    return TemperatureMetrics(minimum=minimum, mean=mean, maximum=maximum, score=score)


def classification_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
    probabilities: np.ndarray,
    *,
    labels: tuple[str, ...],
) -> ClassificationMetrics:
    actual_values = np.asarray(actual, dtype=str)
    predicted_values = np.asarray(predicted, dtype=str)
    probability_values = np.asarray(probabilities, dtype=float)
    if actual_values.shape != predicted_values.shape or actual_values.size == 0:
        raise ValueError("Classification labels must have the same non-empty shape")
    if probability_values.shape != (actual_values.size, len(labels)):
        raise ValueError("Probability matrix shape does not match labels")
    if not np.isfinite(probability_values).all():
        raise ValueError("Classification probabilities must be finite")
    if (probability_values < 0).any() or not np.allclose(probability_values.sum(axis=1), 1.0):
        raise ValueError("Classification probabilities must be valid and sum to one")
    precision, recall, f1, support = precision_recall_fscore_support(
        actual_values,
        predicted_values,
        labels=list(labels),
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": float(support[index]),
        }
        for index, label in enumerate(labels)
    }
    matrix = confusion_matrix(actual_values, predicted_values, labels=list(labels))
    return ClassificationMetrics(
        accuracy=float(accuracy_score(actual_values, predicted_values)),
        balanced_accuracy=float(balanced_accuracy_score(actual_values, predicted_values)),
        macro_precision=float(np.mean(precision)),
        macro_recall=float(np.mean(recall)),
        macro_f1=float(np.mean(f1)),
        log_loss=float(log_loss(actual_values, probability_values, labels=list(labels))),
        per_class=per_class,
        confusion_matrix=tuple(tuple(int(value) for value in row) for row in matrix),
    )


def forecast_skill(model_error: float, benchmark_error: float) -> float:
    if not isfinite(model_error) or not isfinite(benchmark_error):
        raise ValueError("Forecast skill requires finite errors")
    if benchmark_error <= 0:
        raise ValueError("Benchmark error must be positive")
    return 1.0 - model_error / benchmark_error
