# ADR 0002: Persisted cold-start state machine

- Status: accepted
- Date: 2026-07-29

## Decision

Initialization is represented by the ordered phases required by the specification. Infrastructure
bootstrap stops at `INFRASTRUCTURE_READY`; historical ingestion and training belong to a separate,
resumable ML bootstrap. PostgreSQL advisory locking prevents concurrent bootstrap writers.

## Consequences

API liveness is independent from model readiness. Forecast creation returns a structured
`ModelNotInitialized` response until the state reaches `SERVING_READY`.
