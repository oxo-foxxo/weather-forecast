from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta


@dataclass(frozen=True, slots=True)
class DateWindow:
    start: date
    end: date

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("Date window end precedes its start")


@dataclass(frozen=True, slots=True)
class TemporalFold:
    index: int
    train: DateWindow
    validation: DateWindow

    def __post_init__(self) -> None:
        if self.train.end >= self.validation.start:
            raise ValueError("Training and validation windows overlap")


@dataclass(frozen=True, slots=True)
class EvaluationBoundaries:
    pre_holdout: DateWindow
    holdout: DateWindow


def resolve_evaluation_boundaries(
    *,
    first_date: date,
    data_end: date,
    holdout_days: int,
) -> EvaluationBoundaries:
    if holdout_days < 1:
        raise ValueError("Holdout length must be positive")
    holdout_start = data_end - timedelta(days=holdout_days - 1)
    pre_holdout_end = holdout_start - timedelta(days=1)
    if pre_holdout_end < first_date:
        raise ValueError("Insufficient pre-holdout history")
    return EvaluationBoundaries(
        pre_holdout=DateWindow(first_date, pre_holdout_end),
        holdout=DateWindow(holdout_start, data_end),
    )


def expanding_window_folds(
    *,
    first_date: date,
    pre_holdout_end: date,
    splits: int,
    minimum_train_days: int,
    validation_days: int,
) -> tuple[TemporalFold, ...]:
    if splits < 2 or minimum_train_days < 1 or validation_days < 1:
        raise ValueError("Invalid expanding-window configuration")
    available_days = (pre_holdout_end - first_date).days + 1
    required_days = minimum_train_days + splits * validation_days
    if available_days < required_days:
        raise ValueError(f"Insufficient history: need {required_days} days, have {available_days}")
    first_validation_start = pre_holdout_end - timedelta(days=splits * validation_days - 1)
    folds: list[TemporalFold] = []
    for index in range(splits):
        validation_start = first_validation_start + timedelta(days=index * validation_days)
        validation_end = validation_start + timedelta(days=validation_days - 1)
        folds.append(
            TemporalFold(
                index=index,
                train=DateWindow(first_date, validation_start - timedelta(days=1)),
                validation=DateWindow(validation_start, validation_end),
            )
        )
    return tuple(folds)
