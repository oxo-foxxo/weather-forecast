# ADR 0004: Open-Meteo provider adapters

- Status: accepted
- Date: 2026-07-29

## Decision

Open-Meteo supplies historical reference actuals, live observations and the external forecast
benchmark through separate narrow ports. HTTP and response-schema details remain in infrastructure
adapters. Tests mock every provider response.

The default historical model is `best_match`. Its model and resolution may vary through time, so the
source version and immutable payload are included in lineage. A fixed model can be selected through
configuration when methodology consistency is more important than freshness.

## Consequences

Application workflows can replace Open-Meteo without changing domain logic. Provider revisions are
retained as new immutable payloads instead of overwriting prior evidence.
