from __future__ import annotations

from typing import Protocol

from weather_platform.domain.forecast import ModelIdentity
from weather_platform.features.contract import FeatureVector
from weather_platform.modeling.types import ModelPredictions, TargetGroup


class ChampionModels(Protocol):
    @property
    def ready(self) -> bool: ...

    def predict(
        self,
        target_group: TargetGroup,
        vector: FeatureVector,
    ) -> tuple[ModelIdentity, ModelPredictions]: ...

    def reload(self) -> None: ...
