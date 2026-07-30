# ADR 0003: PostgreSQL and MinIO storage split

- Status: accepted
- Date: 2026-07-29

## Decision

PostgreSQL stores operational entities and state transitions. MinIO stores immutable raw payloads,
Parquet datasets, reports and MLflow artifacts. Application, MLflow and Airflow metadata use separate
PostgreSQL databases.

## Consequences

Relational constraints protect operational invariants while large, immutable artifacts keep stable
object identities. Backup and retention policies must cover both stores.
