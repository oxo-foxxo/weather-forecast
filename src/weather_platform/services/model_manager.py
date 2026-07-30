from __future__ import annotations

from dataclasses import dataclass
from threading import RLock

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from weather_platform.application.ports.model_registry import ModelRegistry, RegisteredArtifact
from weather_platform.config.settings import AppSettings
from weather_platform.domain.forecast import ModelIdentity
from weather_platform.features.contract import FeatureVector
from weather_platform.modeling.types import ModelPredictions, TargetGroup
from weather_platform.monitoring import METRICS
from weather_platform.services.model_fixture import deterministic_model_input


@dataclass(frozen=True, slots=True)
class LoadedChampion:
    artifact: RegisteredArtifact
    estimator: BaseEstimator


class ChampionModelManager:
    def __init__(self, *, registry: ModelRegistry, settings: AppSettings) -> None:
        self._registry = registry
        self._settings = settings
        self._lock = RLock()
        self._models: dict[TargetGroup, LoadedChampion] = {}

    @property
    def ready(self) -> bool:
        with self._lock:
            return set(self._models) == set(TargetGroup)

    def reload(self) -> None:
        fixture = deterministic_model_input(self._settings)
        loaded: dict[TargetGroup, LoadedChampion] = {}
        for target_group in TargetGroup:
            artifact = self._registry.resolve_alias(
                model_name=target_group.registered_model_name,
                alias="champion",
            )
            if artifact is None:
                raise RuntimeError(f"Champion alias is absent for {target_group.value}")
            if not self._registry.verify_artifact(artifact, fixture=fixture):
                raise RuntimeError(f"Champion smoke test failed for {target_group.value}")
            loaded[target_group] = LoadedChampion(
                artifact=artifact,
                estimator=self._registry.load(artifact.model_uri),
            )
        with self._lock:
            self._models = loaded
        METRICS.model_info.clear()
        for target_group, champion in loaded.items():
            METRICS.model_info.labels(
                target_group.value,
                champion.artifact.registered_model,
                champion.artifact.version,
            ).set(1)

    def predict(
        self,
        target_group: TargetGroup,
        vector: FeatureVector,
    ) -> tuple[ModelIdentity, ModelPredictions]:
        with self._lock:
            loaded = self._models.get(target_group)
        if loaded is None:
            raise RuntimeError(f"Champion is not loaded for {target_group.value}")
        features = pd.DataFrame([vector.as_dict()])
        values = np.asarray(loaded.estimator.predict(features))
        probabilities: np.ndarray | None = None
        classes: tuple[str, ...] = ()
        if target_group is TargetGroup.CONDITION:
            probabilities = np.asarray(loaded.estimator.predict_proba(features))
            classes = tuple(str(value) for value in loaded.estimator.classes_)
        return (
            ModelIdentity(
                name=loaded.artifact.registered_model,
                version=loaded.artifact.version,
                run_id=loaded.artifact.run_id,
            ),
            ModelPredictions(
                values=values,
                probabilities=probabilities,
                classes=classes,
            ),
        )
