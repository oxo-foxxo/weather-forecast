from datetime import UTC, datetime

import pytest

from weather_platform.domain.bootstrap import (
    BootstrapPhase,
    BootstrapState,
    InvalidBootstrapTransition,
)
from weather_platform.infrastructure.database.bootstrap_repository import _last_stable_phase


def test_bootstrap_happy_path_reaches_serving_ready() -> None:
    state = BootstrapState(BootstrapPhase.UNINITIALIZED, datetime(2026, 7, 29, tzinfo=UTC))
    for phase in (
        BootstrapPhase.INFRASTRUCTURE_READY,
        BootstrapPhase.HISTORY_INGESTED,
        BootstrapPhase.DATA_VALIDATED,
        BootstrapPhase.FEATURES_BUILT,
        BootstrapPhase.MODELS_EVALUATED,
        BootstrapPhase.MODELS_REGISTERED,
        BootstrapPhase.SERVING_READY,
    ):
        state = state.transition(phase)
    assert state.ready


def test_bootstrap_rejects_skipped_phase() -> None:
    state = BootstrapState(BootstrapPhase.UNINITIALIZED, datetime(2026, 7, 29, tzinfo=UTC))
    with pytest.raises(InvalidBootstrapTransition):
        state.transition(BootstrapPhase.FEATURES_BUILT)


def test_bootstrap_failure_requires_reason() -> None:
    state = BootstrapState(BootstrapPhase.INFRASTRUCTURE_READY, datetime.now(UTC))
    with pytest.raises(ValueError, match="failure reason"):
        state.transition(BootstrapPhase.FAILED)


def test_bootstrap_transition_is_idempotent() -> None:
    state = BootstrapState(BootstrapPhase.INFRASTRUCTURE_READY, datetime.now(UTC))
    assert state.transition(BootstrapPhase.INFRASTRUCTURE_READY) is state


def test_bootstrap_rejects_naive_timestamp() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        BootstrapState(BootstrapPhase.UNINITIALIZED, datetime(2026, 7, 29))


def test_resume_recovers_latest_completed_phase() -> None:
    assert (
        _last_stable_phase(
            [
                "download_historical_data",
                "run_data_quality_checks",
                "build_pre_holdout_features",
            ]
        )
        is BootstrapPhase.FEATURES_BUILT
    )
