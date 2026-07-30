from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from weather_platform.modeling.types import TargetGroup

PRIMARY_METRICS: dict[TargetGroup, tuple[str, bool]] = {
    TargetGroup.TEMPERATURE: ("temperature_score", False),
    TargetGroup.WIND_GUST: ("mae", False),
    TargetGroup.CONDITION: ("balanced_accuracy", True),
}


@dataclass(frozen=True, slots=True)
class MetricComparison:
    name: str
    model_value: float
    baseline_value: float
    absolute_change: float
    relative_improvement_percent: float
    higher_is_better: bool


@dataclass(frozen=True, slots=True)
class ChampionPerformance:
    target_group: TargetGroup
    registered_model: str
    version: str
    refit_run_id: str
    selection_run_id: str
    family: str
    holdout_start: date
    holdout_end: date
    primary: MetricComparison
    holdout_metrics: dict[str, float]
    baseline_metrics: dict[str, float]


def compare_primary_metric(
    target_group: TargetGroup,
    *,
    holdout_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
) -> MetricComparison:
    metric_name, higher_is_better = PRIMARY_METRICS[target_group]
    model_value = holdout_metrics[metric_name]
    baseline_value = baseline_metrics[metric_name]
    absolute_change = model_value - baseline_value
    if baseline_value == 0:
        relative_improvement = 0.0
    elif higher_is_better:
        relative_improvement = (model_value - baseline_value) / abs(baseline_value) * 100
    else:
        relative_improvement = (baseline_value - model_value) / abs(baseline_value) * 100
    return MetricComparison(
        name=metric_name,
        model_value=model_value,
        baseline_value=baseline_value,
        absolute_change=absolute_change,
        relative_improvement_percent=relative_improvement,
        higher_is_better=higher_is_better,
    )
