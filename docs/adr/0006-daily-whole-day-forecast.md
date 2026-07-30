# ADR 0006: Forecast the next complete Moscow day

- Status: accepted
- Date: 2026-07-30

## Decision

Each issue cutoff predicts one complete Moscow local calendar day. Training targets require all 24
hourly reference-actual rows for that day. Calendar information for the valid date is allowed because
it is deterministic at issue time; weather observations after cutoff are forbidden.

## Consequences

Target aggregation and feature generation use different time intervals and are persisted separately.
Historical training examples can reproduce the information available at each issue cutoff.
