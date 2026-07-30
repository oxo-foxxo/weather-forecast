from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum


class QualitySeverity(StrEnum):
    WARNING = "warning"
    QUARANTINE = "quarantine"
    CRITICAL = "critical"


class QualityStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class QualityResult:
    dataset: str
    check: str
    severity: QualitySeverity
    status: QualityStatus
    observed_value: float | str | None
    threshold: float | str | None
    interval_start: datetime | None
    interval_end: datetime | None
    details: tuple[tuple[str, str], ...] = ()
