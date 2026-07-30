from __future__ import annotations

from datetime import date

import pytest

from weather_platform.modeling.evaluation.temporal import (
    expanding_window_folds,
    resolve_evaluation_boundaries,
)


def test_holdout_and_expanding_windows_are_strictly_temporal() -> None:
    boundaries = resolve_evaluation_boundaries(
        first_date=date(2020, 1, 1),
        data_end=date(2024, 12, 31),
        holdout_days=365,
    )
    folds = expanding_window_folds(
        first_date=boundaries.pre_holdout.start,
        pre_holdout_end=boundaries.pre_holdout.end,
        splits=3,
        minimum_train_days=365,
        validation_days=90,
    )

    assert boundaries.holdout.start == date(2024, 1, 2)
    assert boundaries.pre_holdout.end < boundaries.holdout.start
    assert len(folds) == 3
    assert all(fold.train.end < fold.validation.start for fold in folds)
    assert folds[-1].validation.end == boundaries.pre_holdout.end


def test_expanding_windows_reject_insufficient_history() -> None:
    with pytest.raises(ValueError, match="Insufficient history"):
        expanding_window_folds(
            first_date=date(2024, 1, 1),
            pre_holdout_end=date(2024, 2, 1),
            splits=2,
            minimum_train_days=30,
            validation_days=7,
        )
