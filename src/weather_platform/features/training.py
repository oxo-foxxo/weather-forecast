from __future__ import annotations

from bisect import bisect_right
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from weather_platform.domain.weather import DailyActual, HourlyWeather, Location
from weather_platform.features.builder import PointInTimeFeatureBuilder
from weather_platform.features.contract import (
    FeatureContractViolation,
    TrainingExample,
)


def build_training_examples(
    builder: PointInTimeFeatureBuilder,
    *,
    hourly_rows: tuple[HourlyWeather, ...],
    daily_actuals: tuple[DailyActual, ...],
    location: Location,
    first_issue_date: date,
    last_issue_date: date,
    issue_hour: int,
    issue_minute: int,
) -> tuple[TrainingExample, ...]:
    if last_issue_date < first_issue_date:
        raise FeatureContractViolation("Training issue-date interval is invalid")
    targets = {row.valid_date: row for row in daily_actuals}
    zone = ZoneInfo(location.timezone)
    ordered_rows = tuple(sorted(hourly_rows, key=lambda row: row.observed_at))
    timestamps = tuple(row.observed_at for row in ordered_rows)
    examples: list[TrainingExample] = []
    issue_date = first_issue_date
    while issue_date <= last_issue_date:
        valid_date = issue_date + timedelta(days=1)
        target = targets.get(valid_date)
        if target is None:
            raise FeatureContractViolation(f"Missing daily target for valid date {valid_date}")
        cutoff = datetime.combine(
            issue_date,
            time(issue_hour, issue_minute),
            tzinfo=zone,
        )
        end_index = bisect_right(timestamps, cutoff)
        start_index = max(0, end_index - builder.minimum_history_hours - 2)
        examples.append(
            TrainingExample(
                features=builder.build(
                    ordered_rows[start_index:end_index],
                    cutoff_time=cutoff,
                    valid_date=valid_date,
                    location=location,
                ),
                targets=target,
            )
        )
        issue_date += timedelta(days=1)
    return tuple(examples)
