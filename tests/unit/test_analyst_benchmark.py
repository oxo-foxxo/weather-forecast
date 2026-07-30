from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from weather_platform.application.benchmark import ImportAnalystForecastsService
from weather_platform.application.ports.benchmark_repository import IssuedBenchmarkForecast
from weather_platform.application.ports.weather_sources import AnalystForecast
from weather_platform.infrastructure.weather_sources.analyst_csv import (
    REQUIRED_COLUMNS,
    AnalystCsvForecastSource,
)


@dataclass
class FakeBenchmarkRepository:
    saved: tuple[AnalystForecast, ...] = ()
    uris: list[str] = field(default_factory=list)

    def save_analyst_forecasts(
        self,
        forecasts: tuple[AnalystForecast, ...],
        *,
        raw_payload_uri: str,
    ) -> int:
        self.saved = forecasts
        self.uris.append(raw_payload_uri)
        return len(forecasts)

    def save_external_forecasts(
        self,
        forecasts: tuple[IssuedBenchmarkForecast, ...],
        *,
        raw_payload_uri: str,
    ) -> int:
        del raw_payload_uri
        return len(forecasts)


def _write_csv(path: Path, *, issue_time: str = "2026-07-29T18:30:00+03:00") -> None:
    probabilities = {
        "clear": 0.7,
        "cloudy": 0.1,
        "fog": 0.05,
        "rain": 0.05,
        "snow": 0.05,
        "thunderstorm": 0.05,
    }
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(REQUIRED_COLUMNS))
        writer.writeheader()
        writer.writerow(
            {
                "location": "moscow",
                "issue_time": issue_time,
                "valid_date": "2026-07-30",
                "target": "weather_class",
                "predicted_value": "clear",
                "probabilities": json.dumps(probabilities),
                "source_id": "forecaster-1",
                "model_version": "desk-v2",
            }
        )


def test_import_analyst_csv_validates_and_persists_rows(tmp_path: Path) -> None:
    path = tmp_path / "forecasts.csv"
    _write_csv(path)
    repository = FakeBenchmarkRepository()

    result = ImportAnalystForecastsService(
        source=AnalystCsvForecastSource(),
        repository=repository,
    ).run(path, expected_location_id="moscow")

    assert result.rows_read == result.rows_inserted == 1
    assert repository.saved[0].probabilities is not None
    assert repository.uris == [path.as_uri()]


def test_analyst_csv_rejects_ambiguous_timestamp(tmp_path: Path) -> None:
    path = tmp_path / "forecasts.csv"
    _write_csv(path, issue_time="2026-07-29T18:30:00")

    with pytest.raises(ValueError, match="Ambiguous issue_time"):
        AnalystCsvForecastSource().read(path)
