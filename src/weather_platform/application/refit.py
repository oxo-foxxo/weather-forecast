from __future__ import annotations

from dataclasses import dataclass

from weather_platform.application.ports.model_decisions import ModelDecisionRepository
from weather_platform.application.ports.model_registry import ModelRegistry, RegisteredArtifact
from weather_platform.config.settings import ModelingSettings
from weather_platform.domain.model_lifecycle import (
    InitialChampionDecision,
    InitialChampionEvidence,
    decide_initial_champion,
)
from weather_platform.modeling.dataset import SupervisedDataset
from weather_platform.modeling.models.candidates import build_candidate
from weather_platform.modeling.training.selection import SelectionResult
from weather_platform.modeling.types import TargetGroup


@dataclass(frozen=True, slots=True)
class RefitResult:
    artifact: RegisteredArtifact
    decision: InitialChampionDecision
    refit_dataset_fingerprint: str


class RefitAndRegisterService:
    def __init__(
        self,
        *,
        registry: ModelRegistry,
        decisions: ModelDecisionRepository,
        modeling_settings: ModelingSettings,
    ) -> None:
        self._registry = registry
        self._decisions = decisions
        self._settings = modeling_settings

    def run(
        self,
        *,
        selection: SelectionResult,
        full_dataset: SupervisedDataset,
        bootstrap_run_id: str,
        critical_quality_passed: bool,
        contracts_passed: bool = True,
        major_seasons_passed: bool = True,
        api_loader_passed: bool = True,
    ) -> RefitResult:
        estimator = build_candidate(
            target_group=selection.target_group,
            family=selection.selected_family,
            parameters=selection.selected_parameters,
            random_seed=self._settings.random_seed,
        )
        estimator.fit(full_dataset.features, full_dataset.targets)
        input_example = full_dataset.features.tail(5)
        refit_fingerprint = _refit_fingerprint(selection, full_dataset)
        frozen = {
            "target_group": selection.target_group.value,
            "family": selection.selected_family.value,
            "feature_count": full_dataset.features.shape[1],
            **selection.selected_parameters,
        }
        artifact = self._registry.log_and_register_refit(
            target_group=selection.target_group,
            estimator=estimator,
            input_example=input_example,
            selection_run_id=selection.selection_run_id,
            evaluation_dataset_fingerprint=selection.dataset_fingerprint,
            refit_dataset_fingerprint=refit_fingerprint,
            bootstrap_run_id=bootstrap_run_id,
            frozen_configuration=frozen,
        )
        smoke_passed = self._registry.verify_artifact(
            artifact,
            fixture=input_example,
        )
        evidence = InitialChampionEvidence(
            sufficient_history=len(full_dataset.dates) >= self._settings.minimum_train_days,
            critical_quality_passed=critical_quality_passed,
            contracts_passed=contracts_passed,
            primary_metric=selection.holdout.primary,
            naive_primary_metric=selection.naive_holdout.primary,
            higher_is_better=selection.target_group is TargetGroup.CONDITION,
            major_seasons_passed=major_seasons_passed,
            probabilities_valid=True,
            artifact_loadable=smoke_passed,
            signature_valid=smoke_passed,
            fixture_inference_deterministic=smoke_passed,
            api_loader_passed=api_loader_passed,
        )
        decision = decide_initial_champion(evidence)
        if decision.approved:
            self._registry.assign_alias(
                model_name=artifact.registered_model,
                alias="champion",
                version=artifact.version,
            )
        self._decisions.save_decision(
            registered_model=artifact.registered_model,
            candidate_version=artifact.version,
            current_champion_version=None,
            decision_type=decision.decision_type,
            reason=decision.reason,
            evaluation_window_start=selection.holdout.start,
            evaluation_window_end=selection.holdout.end,
            metrics={
                "primary": selection.holdout.primary,
                "naive_primary": selection.naive_holdout.primary,
            },
        )
        return RefitResult(
            artifact=artifact,
            decision=decision,
            refit_dataset_fingerprint=refit_fingerprint,
        )


def _refit_fingerprint(
    selection: SelectionResult,
    dataset: SupervisedDataset,
) -> str:
    from hashlib import sha256

    payload = (
        selection.dataset_fingerprint
        + "|"
        + dataset.dates[0].isoformat()
        + "|"
        + dataset.dates[-1].isoformat()
        + "|"
        + str(len(dataset.dates))
    )
    return sha256(payload.encode()).hexdigest()
