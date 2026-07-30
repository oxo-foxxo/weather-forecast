from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from weather_platform.application.ports.benchmark_repository import BenchmarkRepository
from weather_platform.application.ports.weather_sources import AnalystForecastSource


@dataclass(frozen=True, slots=True)
class BenchmarkImportResult:
    rows_read: int
    rows_inserted: int
    source_uri: str


class ImportAnalystForecastsService:
    def __init__(
        self,
        *,
        source: AnalystForecastSource,
        repository: BenchmarkRepository,
    ) -> None:
        self._source = source
        self._repository = repository

    def run(self, path: Path, *, expected_location_id: str) -> BenchmarkImportResult:
        resolved = path.expanduser().resolve(strict=True)
        forecasts = self._source.read(resolved)
        unexpected = sorted(
            {item.location_id for item in forecasts if item.location_id != expected_location_id}
        )
        if unexpected:
            raise ValueError(f"Unexpected forecast locations: {', '.join(unexpected)}")
        source_uri = resolved.as_uri()
        inserted = self._repository.save_analyst_forecasts(
            forecasts,
            raw_payload_uri=source_uri,
        )
        return BenchmarkImportResult(
            rows_read=len(forecasts),
            rows_inserted=inserted,
            source_uri=source_uri,
        )
