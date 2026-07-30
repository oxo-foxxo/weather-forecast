from __future__ import annotations

from datetime import date

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from weather_platform.application.model_performance import (
    ChampionPerformance,
    compare_primary_metric,
)
from weather_platform.config.settings import MlflowSettings
from weather_platform.modeling.types import TargetGroup


class MlflowPerformanceReader:
    def __init__(
        self,
        settings: MlflowSettings,
        *,
        client: MlflowClient | None = None,
    ) -> None:
        self._client = client or MlflowClient(
            tracking_uri=settings.tracking_uri,
            registry_uri=settings.registry_uri,
        )

    def get(self, target_group: TargetGroup) -> ChampionPerformance:
        try:
            version = self._client.get_model_version_by_alias(
                target_group.registered_model_name,
                "champion",
            )
        except MlflowException as exc:
            raise RuntimeError(f"Champion is absent for {target_group.value}") from exc
        refit_run_id = version.run_id
        if refit_run_id is None:
            raise RuntimeError(f"Champion run is absent for {target_group.value}")
        refit_run = self._client.get_run(refit_run_id)
        selection_run_id = refit_run.data.tags.get("selection_run_id")
        if not selection_run_id or selection_run_id == "untracked":
            raise RuntimeError(f"Selection lineage is absent for champion {target_group.value}")
        selection_run = self._client.get_run(selection_run_id)
        holdout_metrics = {
            key.removeprefix("holdout_"): float(value)
            for key, value in selection_run.data.metrics.items()
            if key.startswith("holdout_")
        }
        baseline_metrics = {
            key.removeprefix("naive_holdout_"): float(value)
            for key, value in selection_run.data.metrics.items()
            if key.startswith("naive_holdout_")
        }
        parameters = selection_run.data.params
        return ChampionPerformance(
            target_group=target_group,
            registered_model=target_group.registered_model_name,
            version=str(version.version),
            refit_run_id=refit_run_id,
            selection_run_id=selection_run_id,
            family=refit_run.data.params.get(
                "family",
                parameters.get("selected_family", "unknown"),
            ),
            holdout_start=date.fromisoformat(parameters["holdout_start"]),
            holdout_end=date.fromisoformat(parameters["holdout_end"]),
            primary=compare_primary_metric(
                target_group,
                holdout_metrics=holdout_metrics,
                baseline_metrics=baseline_metrics,
            ),
            holdout_metrics=holdout_metrics,
            baseline_metrics=baseline_metrics,
        )

    def list(self) -> tuple[ChampionPerformance, ...]:
        return tuple(self.get(target_group) for target_group in TargetGroup)

    def sync_to_refit_run(self, performance: ChampionPerformance) -> None:
        refit_run = self._client.get_run(performance.refit_run_id)
        for key, value in performance.holdout_metrics.items():
            self._client.log_metric(
                performance.refit_run_id,
                f"holdout_{key}",
                value,
            )
        for key, value in performance.baseline_metrics.items():
            self._client.log_metric(
                performance.refit_run_id,
                f"naive_holdout_{key}",
                value,
            )
        params = {
            "holdout_start": performance.holdout_start.isoformat(),
            "holdout_end": performance.holdout_end.isoformat(),
            "selection_run_id": performance.selection_run_id,
        }
        for key, param_value in params.items():
            if key not in refit_run.data.params:
                self._client.log_param(performance.refit_run_id, key, param_value)
        self._client.set_tag(
            performance.refit_run_id,
            "performance_metrics_synced",
            "true",
        )
