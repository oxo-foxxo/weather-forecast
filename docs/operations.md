# Operations runbook

## Start and initialize

```bash
cp .env.example .env
make bootstrap
weatherctl stack doctor
make ml-bootstrap
curl --fail http://localhost:8000/health/ready
```

`make bootstrap` must never train models. `make ml-bootstrap` is resumable; inspect
`weatherctl bootstrap status --json` before retrying a failed run.

## Health triage

1. Check `GET /health/live`; failure indicates process/container trouble.
2. Check `GET /health/ready` and `GET /v1/system/status`.
3. Run `weatherctl stack doctor --json`.
4. Inspect `docker compose --profile core logs --tail=200 <service>`.
5. Review Airflow task logs and the persisted bootstrap checkpoint/error.
6. Review Prometheus alerts and Grafana system/data-quality dashboards.

A live but not-ready API is expected before `SERVING_READY`. Do not work around absent champions by
creating aliases manually unless an operator intentionally runs `models promote`.

## Data incidents

For missing or stale observations, identify the last complete Moscow day, run a bounded idempotent
backfill, validate it and rebuild targets:

```bash
weatherctl data backfill --start YYYY-MM-DD --end YYYY-MM-DD
weatherctl data validate --start YYYY-MM-DD --end YYYY-MM-DD
weatherctl data build-targets --start YYYY-MM-DD --end YYYY-MM-DD
```

Raw objects are immutable. A correction creates a new source/version object and upserts the
contracted observation key; never edit MinIO data in place. Critical quality failures block
promotion and should be resolved before retraining.

## Model incidents

```bash
weatherctl models list --json
weatherctl models show --model temperature --json
weatherctl models performance
weatherctl models performance --model condition --json
weatherctl models sync-performance --json
weatherctl models reload
weatherctl models rollback --model temperature
```

Reload is all-or-nothing: all three artifacts must load, validate signatures and produce
deterministic fixture inference before the active set changes. Automatic rollback requires the
configured number of degraded windows. Manual promotion still performs an artifact smoke test and
records a decision. New refit runs inherit selection holdout and naive-baseline metrics. The
one-time `sync-performance` command enriches champions created before that behavior was introduced.

## Forecast and verification

From the host, use the Make targets:

```bash
make evaluate
make evaluate START=YYYY-MM-DD END=YYYY-MM-DD
make forecast-compare DATE=YYYY-MM-DD
```

The equivalent container commands are:

```bash
weatherctl forecast create --json
weatherctl forecast show --date YYYY-MM-DD --json
weatherctl forecast compare --date YYYY-MM-DD
weatherctl evaluate --start YYYY-MM-DD --end YYYY-MM-DD --json
```

Forecast creation refreshes live observations by default and validates only the hours that should
exist at its cutoff. `--no-refresh` is intended for historical replay. Creation is idempotent by
location, cutoff and valid date, and a partial set of model outputs is never committed.
Verification waits for one complete reference actual and stores target-level errors with model
version and MLflow run ID. `forecast compare` reports prediction, actual, signed difference,
classification correctness and model identity; before verification it clearly marks actuals as
pending. Manual range evaluation reports dates without an issued forecast or complete actuals and
continues with the remaining dates instead of failing the whole batch.

## Backup, reset and recovery

Back up PostgreSQL and MinIO together because database rows reference immutable object URIs and
MLflow artifacts. Test restore by migrating a new database to head, restoring objects and loading
all champion aliases.

Local reset deletes volumes and requires an explicit confirmation:

```bash
CONFIRM=destroy-local-data make reset
```

Never use reset as an incident workaround on an environment containing required data.

## Routine checks

- Daily: readiness, forecast completeness, freshness and verification timestamps.
- Weekly: challenger decision, rolling metrics, drift and rare-class support.
- Monthly: restore drill, storage growth, retention and dependency/security updates.
- Before release: Ruff, strict mypy, unit/contract/integration/E2E, migration test, DAG import,
  runtime/Airflow image builds and Compose smoke.
