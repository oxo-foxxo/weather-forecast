# ADR 0001: Layered modular monolith

- Status: accepted
- Date: 2026-07-29

## Decision

The platform is one Python distribution with domain, application, infrastructure and entrypoint
boundaries. Domain code imports no framework or persistence packages. FastAPI, Typer and future
Airflow DAGs invoke the same application use cases.

## Consequences

The local platform remains deployable as a small set of process types without duplicating business
logic. Modules may be extracted later only when operational evidence justifies independent services.
