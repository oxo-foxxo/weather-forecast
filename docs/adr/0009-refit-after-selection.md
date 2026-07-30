# ADR 0009: Refit after selection

Status: accepted.

## Decision

Freeze the selected family and hyperparameters after holdout evaluation, then refit a new serving
artifact on all eligible data. Link selection and refit runs in MLflow.

## Consequences

Reported selection evidence stays unbiased while the deployed artifact uses the available history.
The two estimators have distinct run IDs and dataset fingerprints.
