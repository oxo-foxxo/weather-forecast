# ADR 0008: Temporal holdout and operational replay

Status: accepted.

## Decision

Use expanding-window validation before an untouched final holdout. Add fast and full replay modes
that retrain weekly and predict days sequentially with training data ending at D−1.

## Consequences

Tuning cannot observe final evidence, leakage is testable, and replay provides operational evidence
at higher compute cost. Full replay is excluded from ordinary CI.
