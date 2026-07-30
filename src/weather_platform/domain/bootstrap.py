from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum


class BootstrapPhase(StrEnum):
    UNINITIALIZED = "UNINITIALIZED"
    INFRASTRUCTURE_READY = "INFRASTRUCTURE_READY"
    HISTORY_INGESTED = "HISTORY_INGESTED"
    DATA_VALIDATED = "DATA_VALIDATED"
    FEATURES_BUILT = "FEATURES_BUILT"
    MODELS_EVALUATED = "MODELS_EVALUATED"
    MODELS_REGISTERED = "MODELS_REGISTERED"
    SERVING_READY = "SERVING_READY"
    FAILED = "FAILED"


_NEXT_PHASES: dict[BootstrapPhase, frozenset[BootstrapPhase]] = {
    BootstrapPhase.UNINITIALIZED: frozenset(
        {BootstrapPhase.INFRASTRUCTURE_READY, BootstrapPhase.FAILED}
    ),
    BootstrapPhase.INFRASTRUCTURE_READY: frozenset(
        {BootstrapPhase.HISTORY_INGESTED, BootstrapPhase.FAILED}
    ),
    BootstrapPhase.HISTORY_INGESTED: frozenset(
        {BootstrapPhase.DATA_VALIDATED, BootstrapPhase.FAILED}
    ),
    BootstrapPhase.DATA_VALIDATED: frozenset(
        {BootstrapPhase.FEATURES_BUILT, BootstrapPhase.FAILED}
    ),
    BootstrapPhase.FEATURES_BUILT: frozenset(
        {BootstrapPhase.MODELS_EVALUATED, BootstrapPhase.FAILED}
    ),
    BootstrapPhase.MODELS_EVALUATED: frozenset(
        {BootstrapPhase.MODELS_REGISTERED, BootstrapPhase.FAILED}
    ),
    BootstrapPhase.MODELS_REGISTERED: frozenset(
        {BootstrapPhase.SERVING_READY, BootstrapPhase.FAILED}
    ),
    BootstrapPhase.SERVING_READY: frozenset({BootstrapPhase.FAILED}),
    BootstrapPhase.FAILED: frozenset(),
}


class InvalidBootstrapTransition(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class BootstrapState:
    phase: BootstrapPhase
    updated_at: datetime
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.updated_at.tzinfo is None or self.updated_at.utcoffset() is None:
            raise ValueError("Bootstrap state timestamp must be timezone-aware")
        if self.phase is BootstrapPhase.FAILED and not self.failure_reason:
            raise ValueError("Failed bootstrap state requires a failure reason")
        if self.phase is not BootstrapPhase.FAILED and self.failure_reason is not None:
            raise ValueError("Failure reason is valid only for the FAILED phase")

    @property
    def ready(self) -> bool:
        return self.phase is BootstrapPhase.SERVING_READY

    def transition(
        self,
        target: BootstrapPhase,
        *,
        at: datetime | None = None,
        failure_reason: str | None = None,
    ) -> BootstrapState:
        if target is self.phase:
            return self
        if target not in _NEXT_PHASES[self.phase]:
            raise InvalidBootstrapTransition(f"Cannot transition from {self.phase} to {target}")
        return BootstrapState(
            phase=target,
            updated_at=at or datetime.now(UTC),
            failure_reason=failure_reason,
        )
