from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from weather_platform.config.settings import AppSettings
from weather_platform.infrastructure.database.bootstrap_repository import (
    BootstrapRepository,
    configuration_fingerprint,
)
from weather_platform.infrastructure.database.models import LocationModel


@dataclass(frozen=True, slots=True)
class InfrastructureBootstrapResult:
    run_id: str
    phase: str


def mark_infrastructure_ready(
    session: Session,
    settings: AppSettings,
) -> InfrastructureBootstrapResult:
    repository = BootstrapRepository(session)
    with repository.lock():
        _ensure_location(session, settings)
        run = repository.mark_infrastructure_ready(
            configuration_hash=configuration_fingerprint(
                settings.model_dump_json(exclude={"database": {"password"}})
            ),
            git_commit_sha=_git_commit_sha(),
        )
    return InfrastructureBootstrapResult(str(run.id), run.phase)


def _ensure_location(session: Session, settings: AppSettings) -> None:
    location = settings.location
    statement = (
        insert(LocationModel)
        .values(
            id=location.id,
            name=location.name,
            latitude=Decimal(str(location.latitude)),
            longitude=Decimal(str(location.longitude)),
            timezone=location.timezone,
            active=True,
        )
        .on_conflict_do_update(
            index_elements=[LocationModel.id],
            set_={
                "name": location.name,
                "latitude": Decimal(str(location.latitude)),
                "longitude": Decimal(str(location.longitude)),
                "timezone": location.timezone,
                "active": True,
            },
        )
    )
    session.execute(statement)
    session.commit()


def _git_commit_sha() -> str:
    return os.getenv("GIT_COMMIT_SHA", "uncommitted")
