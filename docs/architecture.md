# Architecture

The repository is a layered modular monolith with independent runtime processes.

```mermaid
flowchart LR
    CLI[Typer CLI] --> APP[Application use cases]
    API[FastAPI] --> APP
    AF[Airflow DAGs] --> APP
    APP --> DOMAIN[Domain]
    APP --> PORTS[Provider and storage ports]
    PORTS --> PG[(PostgreSQL)]
    PORTS --> S3[(MinIO)]
    PORTS --> MF[MLflow]
    PORTS --> OM[Open-Meteo]
```

All persisted timestamps are UTC. Moscow local time is used only for calendar boundaries and feature
derivation. Infrastructure bootstrap and ML bootstrap are separate workflows.

The feature pipeline reads hourly reference actuals through a repository port, applies the historical
cutoff before any lag or rolling calculation, and writes immutable Parquet snapshots through an
object-storage port. Daily targets remain separate from feature vectors.
