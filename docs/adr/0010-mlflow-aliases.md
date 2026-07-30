# ADR 0010: MLflow aliases

Status: accepted.

## Decision

Use MLflow aliases `champion`, `challenger` and `previous_champion` instead of model stages.

## Consequences

Lifecycle intent is explicit, alias movement is auditable, and serving resolves a stable name
without embedding a version. An alias changes only after decision and artifact gates pass.
