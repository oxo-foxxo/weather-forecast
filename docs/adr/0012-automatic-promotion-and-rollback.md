# ADR 0012: Automatic promotion and rollback

Status: accepted.

## Decision

Compare challenger and champion on the same temporal window with moving-block bootstrap. Promote
only after primary, secondary, uncertainty, seasonal, rare-class, data-quality and artifact gates.
Rollback only after consecutive degraded windows and verification of `previous_champion`.

## Consequences

One bad day cannot churn aliases. Every retain/promote/rollback decision is persisted with metrics
and confidence interval, and successful alias changes trigger an all-or-nothing serving reload.
