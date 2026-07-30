from __future__ import annotations

import csv
import json
import math
from datetime import date, datetime
from pathlib import Path

from weather_platform.application.ports.weather_sources import AnalystForecast
from weather_platform.domain.weather import WeatherClass

REQUIRED_COLUMNS = {
    "location",
    "issue_time",
    "valid_date",
    "target",
    "predicted_value",
    "probabilities",
    "source_id",
    "model_version",
}
REGRESSION_TARGETS = {
    "temperature_min",
    "temperature_mean",
    "temperature_max",
    "wind_gust_max",
}
CONDITION_TARGET = "weather_class"


class AnalystCsvForecastSource:
    def read(self, path: Path) -> tuple[AnalystForecast, ...]:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            columns = set(reader.fieldnames or ())
            if columns != REQUIRED_COLUMNS:
                missing = sorted(REQUIRED_COLUMNS - columns)
                extra = sorted(columns - REQUIRED_COLUMNS)
                raise ValueError(f"Invalid CSV columns; missing={missing}, extra={extra}")
            rows = tuple(self._parse_row(row, line=index) for index, row in enumerate(reader, 2))
        if not rows:
            raise ValueError("Analyst forecast CSV cannot be empty")
        keys = [
            (
                item.location_id,
                item.issue_time,
                item.valid_date,
                item.target,
                item.source_id,
                item.model_version,
            )
            for item in rows
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("Analyst forecast CSV contains duplicate issued targets")
        return rows

    @staticmethod
    def _parse_row(row: dict[str, str], *, line: int) -> AnalystForecast:
        try:
            issue_time = datetime.fromisoformat(row["issue_time"])
            valid_date = date.fromisoformat(row["valid_date"])
        except ValueError as exc:
            raise ValueError(f"Invalid date or timestamp at CSV line {line}") from exc
        if issue_time.tzinfo is None or issue_time.utcoffset() is None:
            raise ValueError(f"Ambiguous issue_time at CSV line {line}")
        target = row["target"].strip()
        raw_value = row["predicted_value"].strip()
        probabilities = AnalystCsvForecastSource._probabilities(
            row["probabilities"].strip(),
            target=target,
            line=line,
        )
        if target in REGRESSION_TARGETS:
            try:
                numeric_value = float(raw_value)
            except ValueError as exc:
                raise ValueError(f"Non-numeric predicted_value at CSV line {line}") from exc
            if not math.isfinite(numeric_value):
                raise ValueError(f"Non-finite predicted_value at CSV line {line}")
            if target == "wind_gust_max" and numeric_value < 0:
                raise ValueError(f"Negative wind gust at CSV line {line}")
            predicted_value: float | str = numeric_value
        elif target == CONDITION_TARGET:
            predicted_value = WeatherClass(raw_value).value
        else:
            raise ValueError(f"Unknown target at CSV line {line}: {target}")
        if valid_date <= issue_time.date():
            raise ValueError(f"valid_date must follow issue_time at CSV line {line}")
        location = row["location"].strip()
        source_id = row["source_id"].strip()
        if not location or not source_id:
            raise ValueError(f"location and source_id are required at CSV line {line}")
        return AnalystForecast(
            location_id=location,
            issue_time=issue_time,
            valid_date=valid_date,
            target=target,
            predicted_value=predicted_value,
            probabilities=probabilities,
            source_id=source_id,
            model_version=row["model_version"].strip() or None,
        )

    @staticmethod
    def _probabilities(
        raw: str,
        *,
        target: str,
        line: int,
    ) -> tuple[tuple[str, float], ...] | None:
        if target != CONDITION_TARGET:
            if raw:
                raise ValueError(f"Probabilities are only valid for weather_class at line {line}")
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid probabilities JSON at CSV line {line}") from exc
        labels = {item.value for item in WeatherClass}
        if not isinstance(payload, dict) or set(payload) != labels:
            raise ValueError(f"Probabilities must contain every weather class at line {line}")
        probabilities = tuple(sorted((str(key), float(value)) for key, value in payload.items()))
        if any(not math.isfinite(value) or value < 0 or value > 1 for _, value in probabilities):
            raise ValueError(f"Invalid probability value at CSV line {line}")
        if abs(sum(value for _, value in probabilities) - 1.0) > 1e-6:
            raise ValueError(f"Probabilities must sum to one at CSV line {line}")
        return probabilities
