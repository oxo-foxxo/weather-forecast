# ADR 0007: Three registered target models

Status: accepted.

## Decision

Register temperature, wind-gust and condition as independent MLflow models. Temperature remains a
single multi-output regression model so minimum/mean/maximum are selected and versioned together.

## Consequences

Each target group can use suitable metrics, candidates and promotion thresholds. Serving is ready
only when all three champions load, and a forecast is persisted atomically only with every output.
