from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator

from weather_platform.application.replay import ReplayReport
from weather_platform.config.settings import MlflowSettings
from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.evaluation.temporal import (
    DateWindow,
    EvaluationBoundaries,
)
from weather_platform.modeling.training.selection import HoldoutScore, SelectionResult
from weather_platform.modeling.types import ModelFamily, TargetGroup

EXPERIMENT_NAMES = {
    TargetGroup.TEMPERATURE: "moscow-weather-temperature",
    TargetGroup.WIND_GUST: "moscow-weather-wind-gust",
    TargetGroup.CONDITION: "moscow-weather-condition",
}
SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.compose._column_transformer.make_column_selector",
]


class MlflowSelectionTracker:
    def __init__(
        self,
        settings: MlflowSettings,
        *,
        bootstrap_run_id: str | None = None,
    ) -> None:
        mlflow.set_tracking_uri(settings.tracking_uri)
        mlflow.set_registry_uri(settings.registry_uri)
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.s3_endpoint_url
        self._client = mlflow.MlflowClient(
            tracking_uri=settings.tracking_uri,
            registry_uri=settings.registry_uri,
        )
        self._bootstrap_run_id = bootstrap_run_id

    def log_selection(self, result: SelectionResult) -> str:
        mlflow.set_experiment(EXPERIMENT_NAMES[result.target_group])
        tags = {
            "workflow": "model_selection",
            "target_group": result.target_group.value,
            "dataset_fingerprint": result.dataset_fingerprint,
            "source_git_commit": _git_commit(),
            "bootstrap_run_id": self._bootstrap_run_id or "manual",
        }
        with mlflow.start_run(run_name="selection", tags=tags) as parent:
            mlflow.log_params(
                {
                    "selected_family": result.selected_family.value,
                    **{
                        f"selected_{key}": value
                        for key, value in result.selected_parameters.items()
                    },
                    "pre_holdout_start": result.boundaries.pre_holdout.start.isoformat(),
                    "pre_holdout_end": result.boundaries.pre_holdout.end.isoformat(),
                    "holdout_start": result.holdout.start.isoformat(),
                    "holdout_end": result.holdout.end.isoformat(),
                }
            )
            mlflow.log_metrics(
                {
                    **{f"holdout_{key}": value for key, value in result.holdout.metrics.items()},
                    **{
                        f"naive_holdout_{key}": value
                        for key, value in result.naive_holdout.metrics.items()
                    },
                }
            )
            mlflow.log_dict(
                {
                    "target_group": result.target_group.value,
                    "dataset_fingerprint": result.dataset_fingerprint,
                    "folds": [
                        {
                            "index": fold.index,
                            "train": [fold.train.start.isoformat(), fold.train.end.isoformat()],
                            "validation": [
                                fold.validation.start.isoformat(),
                                fold.validation.end.isoformat(),
                            ],
                        }
                        for fold in result.folds
                    ],
                },
                "evaluation/dataset_metadata.json",
            )
            signature = infer_signature(
                result.input_example,
                result.estimator.predict(result.input_example),
            )
            mlflow.sklearn.log_model(
                result.estimator,
                name="selection-model",
                signature=signature,
                input_example=result.input_example,
                skops_trusted_types=SKOPS_TRUSTED_TYPES,
            )
            for candidate in result.candidates:
                with mlflow.start_run(
                    run_name=f"candidate-{candidate.family.value}",
                    nested=True,
                    tags={"parent_selection_run_id": parent.info.run_id},
                ):
                    mlflow.log_params({"family": candidate.family.value, **candidate.parameters})
                    mlflow.log_metric("cv_primary", candidate.aggregate_primary)
                    for fold in candidate.folds:
                        mlflow.log_metrics(
                            {
                                f"fold_{fold.fold}_{key}": value
                                for key, value in fold.metrics.items()
                            }
                        )
            return str(parent.info.run_id)

    def latest_selection_run_id(self, target_group: TargetGroup) -> str:
        experiment = self._client.get_experiment_by_name(EXPERIMENT_NAMES[target_group])
        if experiment is None:
            raise RuntimeError(f"Selection experiment is absent for {target_group.value}")
        runs = self._client.search_runs(
            [experiment.experiment_id],
            filter_string=("tags.workflow = 'model_selection' and attributes.status = 'FINISHED'"),
            order_by=["attributes.start_time DESC"],
            max_results=1,
        )
        if not runs:
            raise RuntimeError(f"Selection run is absent for {target_group.value}")
        return str(runs[0].info.run_id)

    def load_selection(
        self,
        dataset: SupervisedDataset,
        *,
        target_group: TargetGroup,
        run_id: str,
    ) -> SelectionResult:
        run = self._client.get_run(run_id)
        parameters = run.data.params
        metrics = run.data.metrics
        selected_parameters = {
            key.removeprefix("selected_"): _parse_parameter(
                key.removeprefix("selected_"),
                value,
            )
            for key, value in parameters.items()
            if key.startswith("selected_") and key != "selected_family"
        }
        holdout = DateWindow(
            date.fromisoformat(parameters["holdout_start"]),
            date.fromisoformat(parameters["holdout_end"]),
        )
        boundaries = EvaluationBoundaries(
            pre_holdout=DateWindow(
                date.fromisoformat(parameters["pre_holdout_start"]),
                date.fromisoformat(parameters["pre_holdout_end"]),
            ),
            holdout=holdout,
        )
        holdout_metrics = {
            key.removeprefix("holdout_"): value
            for key, value in metrics.items()
            if key.startswith("holdout_")
        }
        naive_metrics = {
            key.removeprefix("naive_holdout_"): value
            for key, value in metrics.items()
            if key.startswith("naive_holdout_")
        }
        primary_metric = {
            TargetGroup.TEMPERATURE: "temperature_score",
            TargetGroup.WIND_GUST: "mae",
            TargetGroup.CONDITION: "balanced_accuracy",
        }[target_group]
        input_example = dataset.select(start=holdout.start, end=holdout.end).features.head(5)
        return SelectionResult(
            target_group=target_group,
            boundaries=boundaries,
            folds=(),
            candidates=(),
            selected_family=ModelFamily(parameters["selected_family"]),
            selected_parameters=selected_parameters,
            holdout=HoldoutScore(
                primary=holdout_metrics[primary_metric],
                metrics=holdout_metrics,
                start=holdout.start,
                end=holdout.end,
            ),
            naive_holdout=HoldoutScore(
                primary=naive_metrics[primary_metric],
                metrics=naive_metrics,
                start=holdout.start,
                end=holdout.end,
            ),
            estimator=BaseEstimator(),
            dataset_fingerprint=str(run.data.tags["dataset_fingerprint"]),
            input_example=input_example,
            selection_run_id=run_id,
        )


class MlflowReplayTracker:
    def __init__(self, settings: MlflowSettings) -> None:
        mlflow.set_tracking_uri(settings.tracking_uri)
        mlflow.set_registry_uri(settings.registry_uri)
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.s3_endpoint_url

    def log_replay(
        self,
        report: ReplayReport,
        *,
        dataset_fingerprint: str,
        selection_run_id: str | None,
    ) -> str:
        mlflow.set_experiment(f"{EXPERIMENT_NAMES[report.target_group]}-operational-replay")
        with mlflow.start_run(
            run_name=f"{report.mode.value}-replay",
            tags={
                "workflow": "operational_replay",
                "target_group": report.target_group.value,
                "dataset_fingerprint": dataset_fingerprint,
                "selection_run_id": selection_run_id or "untracked",
                "source_git_commit": _git_commit(),
            },
        ) as run:
            mlflow.log_params(
                {
                    "mode": report.mode.value,
                    "start_date": report.start_date.isoformat(),
                    "end_date": report.end_date.isoformat(),
                    "observations": report.observations,
                    "model_versions": report.model_versions,
                    "retrain_days": 7,
                }
            )
            mlflow.log_metrics(report.metrics)
            mlflow.log_dict(
                {
                    "dataset_fingerprint": dataset_fingerprint,
                    "selection_run_id": selection_run_id,
                    "metrics": report.metrics,
                },
                "evaluation/replay-report.json",
            )
            return str(run.info.run_id)


def _git_commit() -> str:
    git_path = Path(__file__).resolve().parents[4] / ".git"
    if git_path.is_file():
        pointer = git_path.read_text(encoding="utf-8").strip()
        if not pointer.startswith("gitdir: "):
            return "uncommitted"
        git_path = (git_path.parent / pointer.removeprefix("gitdir: ")).resolve()
    head_path = git_path / "HEAD"
    if not head_path.is_file():
        return "uncommitted"
    head = head_path.read_text(encoding="utf-8").strip()
    if not head.startswith("ref: "):
        return head
    reference = git_path / head.removeprefix("ref: ")
    if not reference.is_file():
        return "uncommitted"
    return reference.read_text(encoding="utf-8").strip()


def _parse_parameter(name: str, value: str) -> float | int:
    if name in {"depth", "iterations", "max_leaf_nodes"}:
        return int(value)
    return float(value)
