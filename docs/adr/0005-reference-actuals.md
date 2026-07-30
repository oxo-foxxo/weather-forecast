# ADR 0005: Historical values are reference actuals

- Status: accepted
- Date: 2026-07-29

## Decision

Historical provider values are named reference actuals. They are not described as direct physical
station observations unless a future station adapter provides that provenance.

## Consequences

Model metrics measure agreement with the selected reference dataset. Reports and model cards must
identify the provider, model, interval and dataset fingerprint.
