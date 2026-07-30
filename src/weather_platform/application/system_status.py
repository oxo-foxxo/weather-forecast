from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from weather_platform.domain.bootstrap import BootstrapPhase
from weather_platform.infrastructure.database.bootstrap_repository import BootstrapRepository


@dataclass(frozen=True, slots=True)
class SystemStatus:
    phase: BootstrapPhase
    ready: bool
    detail: str


def get_system_status(session: Session) -> SystemStatus:
    repository = BootstrapRepository(session)
    state = repository.to_state(repository.latest())
    if state.ready:
        return SystemStatus(state.phase, True, "Champion models are ready for serving")
    return SystemStatus(
        state.phase,
        False,
        f"ML bootstrap has not reached {BootstrapPhase.SERVING_READY}",
    )
