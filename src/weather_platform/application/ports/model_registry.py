from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd
from sklearn.base import BaseEstimator

from weather_platform.modeling.types import TargetGroup


@dataclass(frozen=True, slots=True)
class RegisteredArtifact:
    registered_model: str
    version: str
    run_id: str
    model_uri: str


class ModelRegistry(Protocol):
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
    ) -> RegisteredArtifact: ...

    def verify_artifact(
        self,
        artifact: RegisteredArtifact,
        *,
        fixture: pd.DataFrame,
    ) -> bool: ...

    def assign_alias(self, *, model_name: str, alias: str, version: str) -> None: ...

    def resolve_alias(self, *, model_name: str, alias: str) -> RegisteredArtifact | None: ...

    def resolve_version(self, *, model_name: str, version: str) -> RegisteredArtifact: ...

    def delete_alias(self, *, model_name: str, alias: str) -> None: ...

    def load(self, model_uri: str) -> BaseEstimator: ...
