# ADR 0011: Airflow LocalExecutor

Status: accepted.

## Decision

Run Airflow 3.3 with LocalExecutor and PostgreSQL metadata for the single-machine deployment.

## Consequences

LocalExecutor supports concurrent local tasks without an external queue. It fits the reproducible
Docker Compose environment but must be replaced by a distributed executor for multi-node scaling.
