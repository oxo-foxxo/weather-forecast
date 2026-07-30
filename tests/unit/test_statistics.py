from __future__ import annotations

import numpy as np
import pytest

from weather_platform.modeling.evaluation.statistics import moving_block_bootstrap


def test_moving_block_bootstrap_is_paired_and_deterministic() -> None:
    champion = np.asarray([2.0, 3.0, 2.5, 4.0, 3.5, 2.2])
    challenger = champion - 0.5

    first = moving_block_bootstrap(
        champion,
        challenger,
        block_length=2,
        samples=100,
        confidence_level=0.95,
        random_seed=42,
    )
    second = moving_block_bootstrap(
        champion,
        challenger,
        block_length=2,
        samples=100,
        confidence_level=0.95,
        random_seed=42,
    )

    assert first == second
    assert first.mean_difference == pytest.approx(0.5)
    assert first.confidence_interval_low > 0
    assert first.observation_count == 6
