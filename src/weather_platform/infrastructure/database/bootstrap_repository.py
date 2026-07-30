from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from hashlib import sha256
from typing import Any, cast

from sqlalchemy import Select, delete, select, text
from sqlalchemy.engine import CursorResult
from sqlalchemy.orm import Session

from weather_platform.domain.bootstrap import BootstrapPhase, BootstrapState
from weather_platform.infrastructure.database.models import BootstrapRunModel

BOOTSTRAP_ADVISORY_LOCK_ID = 871_904_311


class BootstrapLockUnavailable(RuntimeError):
    pass


class BootstrapRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    @contextmanager
    def lock(self) -> Iterator[None]:
        acquired = self._session.execute(
            text("SELECT pg_try_advisory_lock(:lock_id)"),
            {"lock_id": BOOTSTRAP_ADVISORY_LOCK_ID},
        ).scalar_one()
        if not acquired:
            raise BootstrapLockUnavailable("Another bootstrap workflow owns the advisory lock")
        try:
            yield
        finally:
            self._session.execute(
                text("SELECT pg_advisory_unlock(:lock_id)"),
                {"lock_id": BOOTSTRAP_ADVISORY_LOCK_ID},
            )

    def latest(self) -> BootstrapRunModel | None:
        statement: Select[tuple[BootstrapRunModel]] = (
            select(BootstrapRunModel)
            .order_by(BootstrapRunModel.started_at.desc(), BootstrapRunModel.id.desc())
            .limit(1)
        )
        return self._session.execute(statement).scalar_one_or_none()

    def mark_infrastructure_ready(
        self,
        *,
        configuration_hash: str,
        git_commit_sha: str,
    ) -> BootstrapRunModel:
        latest = self.latest()
        if latest is not None and latest.phase != BootstrapPhase.FAILED:
            return latest
        run = BootstrapRunModel(
            status="RUNNING",
            phase=BootstrapPhase.INFRASTRUCTURE_READY,
            configuration_hash=configuration_hash,
            git_commit_sha=git_commit_sha,
            completed_checkpoints=[BootstrapPhase.INFRASTRUCTURE_READY],
        )
        self._session.add(run)
        self._session.commit()
        return run

    def start_or_resume(
        self,
        *,
        configuration_hash: str,
        git_commit_sha: str,
    ) -> BootstrapRunModel:
        latest = self.latest()
        if latest is not None and latest.status == "RUNNING":
            return latest
        if latest is not None and latest.phase == BootstrapPhase.SERVING_READY:
            return latest
        if latest is not None and latest.status == "FAILED":
            latest.status = "RUNNING"
            latest.phase = _last_stable_phase(latest.completed_checkpoints)
            latest.error_details = None
            latest.finished_at = None
            latest.updated_at = datetime.now(UTC)
            self._session.commit()
            return latest
        completed = list(latest.completed_checkpoints) if latest is not None else []
        run = BootstrapRunModel(
            status="RUNNING",
            phase=BootstrapPhase.INFRASTRUCTURE_READY,
            configuration_hash=configuration_hash,
            git_commit_sha=git_commit_sha,
            completed_checkpoints=list(dict.fromkeys([*completed, "acquire_bootstrap_lock"])),
        )
        self._session.add(run)
        self._session.commit()
        return run

    def record_checkpoint(
        self,
        *,
        step: str,
        phase: BootstrapPhase | None = None,
        fingerprints: dict[str, str] | None = None,
    ) -> BootstrapRunModel:
        run = self.latest()
        if run is None or run.status != "RUNNING":
            raise RuntimeError("No active bootstrap run")
        checkpoints = list(run.completed_checkpoints)
        if step not in checkpoints:
            checkpoints.append(step)
        run.completed_checkpoints = checkpoints
        if phase is not None:
            run.phase = phase
        if fingerprints:
            run.dataset_fingerprints = {
                **run.dataset_fingerprints,
                **fingerprints,
            }
        run.updated_at = datetime.now(UTC)
        self._session.commit()
        return run

    def record_boundaries(
        self,
        *,
        history_start: date,
        data_end: date,
    ) -> BootstrapRunModel:
        run = self.latest()
        if run is None or run.status != "RUNNING":
            raise RuntimeError("No active bootstrap run")
        run.history_start = history_start
        run.data_end = data_end
        run.updated_at = datetime.now(UTC)
        self._session.commit()
        return run

    def complete(self) -> BootstrapRunModel:
        latest = self.latest()
        if latest is not None and latest.status == "SUCCEEDED":
            return latest
        run = self.record_checkpoint(
            step="release_lock",
            phase=BootstrapPhase.SERVING_READY,
        )
        run.status = "SUCCEEDED"
        run.finished_at = datetime.now(UTC)
        self._session.commit()
        return run

    def fail(self, *, step: str, error: str) -> BootstrapRunModel:
        run = self.latest()
        if run is None:
            raise RuntimeError("No bootstrap run to fail")
        run.phase = BootstrapPhase.FAILED
        run.status = "FAILED"
        run.error_details = f"{step}: {error}"
        run.finished_at = datetime.now(UTC)
        run.updated_at = datetime.now(UTC)
        self._session.commit()
        return run

    def reset_state(self) -> int:
        result = cast(CursorResult[Any], self._session.execute(delete(BootstrapRunModel)))
        self._session.commit()
        return int(result.rowcount or 0)

    @staticmethod
    def to_state(run: BootstrapRunModel | None) -> BootstrapState:
        if run is None:
            return BootstrapState(BootstrapPhase.UNINITIALIZED, datetime.now(UTC))
        return BootstrapState(
            BootstrapPhase(run.phase),
            run.updated_at,
            run.error_details,
        )


def configuration_fingerprint(redacted_configuration: str) -> str:
    return sha256(redacted_configuration.encode("utf-8")).hexdigest()


def _last_stable_phase(checkpoints: list[str]) -> BootstrapPhase:
    phase_steps = (
        (BootstrapPhase.SERVING_READY, "run_readiness_check"),
        (BootstrapPhase.MODELS_REGISTERED, "register_initial_model_versions"),
        (BootstrapPhase.MODELS_EVALUATED, "execute_final_holdout_evaluation"),
        (BootstrapPhase.FEATURES_BUILT, "build_pre_holdout_features"),
        (BootstrapPhase.DATA_VALIDATED, "run_data_quality_checks"),
        (BootstrapPhase.HISTORY_INGESTED, "download_historical_data"),
    )
    completed = {str(checkpoint) for checkpoint in checkpoints}
    for phase, step in phase_steps:
        if step in completed or phase.value in completed:
            return phase
    return BootstrapPhase.INFRASTRUCTURE_READY
