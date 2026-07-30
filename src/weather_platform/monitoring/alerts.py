from __future__ import annotations

import structlog

logger = structlog.get_logger()


class StructuredLogAlertPublisher:
    def publish(
        self,
        *,
        alert_name: str,
        severity: str,
        status: str,
        summary: str,
    ) -> None:
        logger.warning(
            "monitoring_alert",
            alert_name=alert_name,
            severity=severity,
            alert_status=status,
            safe_message=summary,
        )
