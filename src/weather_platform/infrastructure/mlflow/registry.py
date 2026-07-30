from __future__ import annotations

import os

import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator

from weather_platform.application.ports.model_registry import RegisteredArtifact
from weather_platform.config.settings import MlflowSettings
from weather_platform.infrastructure.mlflow.tracking import (
    EXPERIMENT_NAMES,
    SKOPS_TRUSTED_TYPES,
    _git_commit,
)
from weather_platform.modeling.types import TargetGroup


class MlflowModelRegistry:
    def __init__(self, settings: MlflowSettings) -> None:
        mlflow.set_tracking_uri(settings.tracking_uri)
        mlflow.set_registry_uri(settings.registry_uri)
        os.environ["MLFLOW_S3_ENDPOINT_URL"] = settings.s3_endpoint_url
        os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
        self._client = MlflowClient(
            tracking_uri=settings.tracking_uri,
            registry_uri=settings.registry_uri,
        )

    def log_and_register_refit(
        self,
        *,
        target_group: TargetGroup,
        estimator: BaseEstimator,
        input_example: pd.DataFrame,
        selection_run_id: str | None,
        evaluation_dataset_fingerprint: str,
        refit_dataset_fingerprint: str,
        bootstrap_run_id: str,
        frozen_configuration: dict[str, str | float | int],
    ) -> RegisteredArtifact:
        mlflow.set_experiment(EXPERIMENT_NAMES[target_group])
        predictions = estimator.predict(input_example)
        signature = infer_signature(input_example, predictions)
        tags = {
            "workflow": "refit",
            "target_group": target_group.value,
            "selection_run_id": selection_run_id or "untracked",
            "evaluation_dataset_fingerprint": evaluation_dataset_fingerprint,
            "refit_dataset_fingerprint": refit_dataset_fingerprint,
            "bootstrap_run_id": bootstrap_run_id,
            "source_git_commit": _git_commit(),
        }
        selection_metrics: dict[str, float] = {}
        selection_parameters: dict[str, str] = {}
        if selection_run_id is not None:
            selection_run = self._client.get_run(selection_run_id)
            selection_metrics = {
                key: float(value) for key, value in selection_run.data.metrics.items()
            }
            selection_parameters = {
                key: selection_run.data.params[key]
                for key in (
                    "holdout_start",
                    "holdout_end",
                    "pre_holdout_start",
                    "pre_holdout_end",
                )
                if key in selection_run.data.params
            }
        with mlflow.start_run(run_name="refit", tags=tags) as run:
            mlflow.log_params({**frozen_configuration, **selection_parameters})
            if selection_metrics:
                mlflow.log_metrics(selection_metrics)
            mlflow.log_dict(frozen_configuration, "configuration/frozen-model.json")
            model_info = mlflow.sklearn.log_model(
                estimator,
                name="model",
                signature=signature,
                input_example=input_example,
                skops_trusted_types=SKOPS_TRUSTED_TYPES,
            )
            version = mlflow.register_model(
                model_info.model_uri,
                target_group.registered_model_name,
            )
        return RegisteredArtifact(
            registered_model=target_group.registered_model_name,
            version=str(version.version),
            run_id=str(run.info.run_id),
            model_uri=f"models:/{target_group.registered_model_name}/{version.version}",
        )

    def verify_artifact(
        self,
        artifact: RegisteredArtifact,
        *,
        fixture: pd.DataFrame,
    ) -> bool:
        try:
            estimator = self.load(artifact.model_uri)
            first = np.asarray(estimator.predict(fixture))
            second = np.asarray(estimator.predict(fixture))
            pyfunc_model = mlflow.pyfunc.load_model(artifact.model_uri)
            input_schema = pyfunc_model.metadata.get_input_schema()
            pyfunc_fixture = (
                fixture.loc[:, input_schema.input_names()] if input_schema is not None else fixture
            )
            pyfunc_predictions = np.asarray(pyfunc_model.predict(pyfunc_fixture))
        except Exception:
            return False
        if first.shape != second.shape or first.shape != pyfunc_predictions.shape:
            return False
        if not bool(np.array_equal(first, second)):
            return False
        if np.issubdtype(first.dtype, np.number):
            return bool(np.isfinite(first.astype(float)).all())
        return True

    def assign_alias(self, *, model_name: str, alias: str, version: str) -> None:
        self._client.set_registered_model_alias(model_name, alias, version)

    def resolve_alias(self, *, model_name: str, alias: str) -> RegisteredArtifact | None:
        try:
            version = self._client.get_model_version_by_alias(model_name, alias)
        except mlflow.exceptions.MlflowException:
            return None
        return RegisteredArtifact(
            registered_model=model_name,
            version=str(version.version),
            run_id=str(version.run_id),
            model_uri=f"models:/{model_name}@{alias}",
        )

    def resolve_version(self, *, model_name: str, version: str) -> RegisteredArtifact:
        model_version = self._client.get_model_version(model_name, version)
        return RegisteredArtifact(
            registered_model=model_name,
            version=str(model_version.version),
            run_id=str(model_version.run_id),
            model_uri=f"models:/{model_name}/{model_version.version}",
        )

    def delete_alias(self, *, model_name: str, alias: str) -> None:
        try:
            self._client.delete_registered_model_alias(model_name, alias)
        except mlflow.exceptions.MlflowException:
            return

    def load(self, model_uri: str) -> BaseEstimator:
        model: BaseEstimator = mlflow.sklearn.load_model(model_uri)
        return model
