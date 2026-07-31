# Moscow Weather Forecasting MLOps Platform

Local MLOps project for forecasting the next complete Moscow calendar day without using
observations published after the issue cutoff. It predicts daily minimum/mean/maximum temperature,
maximum wind gust and a weather class. This is an experimental system, not an official
meteorological service.

## Scope

The repository includes temporal data contracts, immutable raw and feature artifacts,
expanding-window model selection and an untouched final holdout. Operational replay, MLflow
Registry aliases, resumable cold start, scheduled verification and automatic promotion or rollback
cover the model lifecycle. FastAPI and Typer provide typed interfaces; Docker Compose,
Prometheus, Grafana and fixture-based CI cover local operation and verification.

## Architecture

```mermaid
flowchart LR
    OM[Open-Meteo] --> ING[Ingestion and contracts]
    CSV[Analyst CSV] --> BENCH[Benchmark adapter]
    ING --> PG[(PostgreSQL)]
    ING --> S3[(MinIO)]
    PG --> FEAT[Point-in-time features]
    S3 --> FEAT
    FEAT --> SEL[Selection and replay]
    SEL --> MF[MLflow Tracking and Registry]
    MF --> SERVE[Champion model manager]
    SERVE --> API[FastAPI]
    SERVE --> CLI[Typer CLI]
    AF[Airflow LocalExecutor] --> ING
    AF --> SEL
    AF --> SERVE
    API --> PROM[Prometheus]
    PROM --> GRAF[Grafana]
    PROM --> ALERT[Alertmanager]
```

The codebase is a layered modular monolith: domain and application layers depend only on narrow
ports; PostgreSQL, MinIO, MLflow and Open-Meteo are infrastructure adapters.

## Cold-start lifecycle

The persisted state machine is:

`UNINITIALIZED → INFRASTRUCTURE_READY → HISTORY_INGESTED → DATA_VALIDATED → FEATURES_BUILT →
MODELS_EVALUATED → MODELS_REGISTERED → SERVING_READY`.

Every bootstrap task records a checkpoint. `bootstrap resume` skips completed work with the same
configuration fingerprint. A failure records the task and error and never assigns a placeholder
champion.

Infrastructure bootstrap and ML bootstrap are intentionally separate:

- `make bootstrap` starts services, migrates schemas, creates buckets and records
  `INFRASTRUCTURE_READY`;
- `make ml-bootstrap` downloads history, validates it, selects/refits/registers all three models,
  loads them and reaches `SERVING_READY`.

API liveness remains healthy during cold start. Readiness is false and forecast creation returns
structured `503 ModelNotInitialized` until all three champion models are loaded.

## Historical and temporal boundaries

The full local profile starts at `2018-01-01`; the effective end is always the last complete Moscow
local day. Reference actuals can be reanalysis or model-derived values and are not claimed to be
direct station measurements. Every timestamp is stored in UTC; Moscow time is used for daily
boundaries and issue scheduling.

Model selection uses expanding-window validation only before the final holdout. The default holdout
is the latest 365 complete days and is never used for tuning. Fast replay covers the latest 30
holdout days; full replay covers the complete holdout and retrains on a weekly cadence using only
data available before each predicted day.

After a family and hyperparameters are selected, the model is refit on all eligible data. This
separates unbiased selection evidence from the artifact intended for serving.

## Point-in-time features and targets

Feature snapshots apply the issue cutoff before any lag, rolling or categorical calculation. The
snapshot includes its contract version, feature timestamp, valid date, fingerprint and immutable
MinIO URI. Targets are never present in feature columns.

The three registered target groups are:

- `moscow-weather-temperature`: daily minimum, mean and maximum °C;
- `moscow-weather-wind-gust`: daily maximum wind gust in m/s;
- `moscow-weather-condition`: clear, cloudy, fog, rain, snow or thunderstorm with a complete
  probability vector.

The scheduled issue time is 18:30 `Europe/Moscow`; the valid date is the next complete local day.

## Quick start

Requirements: Docker with Compose, Python 3.12 and `uv`.

```bash
cp .env.example .env
make install
make bootstrap
make ml-bootstrap
curl http://localhost:8000/health/ready
make forecast
make model-performance
make forecast-compare
```

For a reduced deterministic profile:

```bash
make demo
```

Reset is explicit and destructive:

```bash
CONFIRM=destroy-local-data make reset
```

## Service URLs

| Service | URL |
|---|---|
| FastAPI / OpenAPI | <http://localhost:8000> / <http://localhost:8000/docs> |
| Airflow | <http://localhost:8080> |
| MLflow | <http://localhost:15000> |
| MinIO console | <http://localhost:9001> |
| Prometheus | <http://localhost:9090> |
| Alertmanager | <http://localhost:9093> |
| Grafana | <http://localhost:3000> |

The local interface credentials from `.env` are:

| Interface | Username | Password |
|---|---|---|
| Airflow | `admin` | `admin_local_only` |
| MinIO | `minio` | `minio_local_only` |
| Grafana | `admin` | `admin_local_only` |
| MLflow, Prometheus, Alertmanager, FastAPI | no login | no password |

Names such as `mlflow`, `minio` and `postgres` are internal Docker DNS names. From the host browser,
always use the `localhost` URLs above. MLflow listens on port `5000` inside Compose and is exposed
on `15000` by default because macOS Control Center can occupy host port `5000`. To override it, set
`WEATHER_MLFLOW_HOST_PORT` in `.env`; do not change the internal
`WEATHER_MLFLOW__TRACKING_URI=http://mlflow:5000`.

## Airflow DAGs

| DAG | Schedule | Responsibility |
|---|---|---|
| `weather_initial_bootstrap` | manual | resumable history-to-serving initialization |
| `weather_backfill` | manual | bounded historical repair/backfill |
| `weather_daily_forecast` | `30 18 * * *` Moscow | ingest eligible observations, benchmark and issue D+1 forecast |
| `weather_daily_verification` | `30 6 * * *` Moscow | fetch reference actuals and evaluate issued forecasts |
| `weather_weekly_training` | `0 3 * * 0` Moscow | train challenger, compare, promote/reload or retain |

DAG files contain no parse-time network calls and delegate work to application services.

## MLflow and lifecycle

Separate MLflow experiments track candidate folds, holdout evidence, operational replay and refit.
Three registered models use `champion`, `challenger` and `previous_champion` aliases. Initial
champions require data, baseline, seasonal, probability, signature and deterministic loading gates.
Champion refit runs also contain the linked holdout and naive-baseline metrics, so the MLflow run
page shows serving lineage and selection quality together.

Weekly challengers are compared with the champion on the same holdout using moving-block bootstrap.
Promotion requires primary improvement, bounded secondary degradation, quality/seasonal/rare-class
gates and artifact smoke tests. Rollback requires consecutive degraded windows and a verified
previous artifact. Alias changes are followed by an all-or-nothing API model reload.

## CLI

Run operational commands in the application container so they use the same network and locked
environment as Airflow:

Common commands have Make targets and can be run from the host as `make evaluate`,
`make forecast-compare` and `make model-performance`. `weatherctl` itself is installed inside the
application container, so `make weatherctl ...` and a bare host-side `weatherctl ...` are not valid
commands. Optional dates can be passed as `make evaluate START=2026-07-30 END=2026-07-30` and
`make forecast-compare DATE=2026-07-30`.

```bash
docker compose exec weather-api weatherctl stack doctor
docker compose exec weather-api weatherctl bootstrap status
docker compose exec weather-api weatherctl bootstrap run
docker compose exec weather-api weatherctl bootstrap resume
docker compose exec weather-api weatherctl data backfill --start 2018-01-01 --end 2026-07-28
docker compose exec weather-api weatherctl data validate
docker compose exec weather-api weatherctl features build --as-of 2026-07-29T18:30:00+03:00
docker compose exec weather-api weatherctl train all
docker compose exec weather-api weatherctl evaluate --start 2025-07-29 --end 2026-07-28
docker compose exec weather-api weatherctl replay run --mode full
docker compose exec weather-api weatherctl forecast create
docker compose exec weather-api weatherctl forecast show --date 2026-07-30
docker compose exec weather-api weatherctl forecast compare --date 2026-07-30
docker compose exec weather-api weatherctl benchmark import-csv forecasts.csv
docker compose exec weather-api weatherctl models list
docker compose exec weather-api weatherctl models performance
docker compose exec weather-api weatherctl models performance --model temperature --json
docker compose exec weather-api weatherctl models promote --model temperature --version 7
docker compose exec weather-api weatherctl models rollback --model temperature
docker compose exec weather-api weatherctl models reload
```

`forecast create` refreshes available live observations before inference. Use `--no-refresh` only
for a deliberate historical replay. `models performance` prints all champion holdout metrics
against the naive baseline; `forecast compare` prints each exact prediction, reference actual,
difference, model version and MLflow lineage. Reference actuals appear only after the valid local
day is complete and `weatherctl evaluate` has run. Commands support `--json`, return non-zero on
failure and never print credentials.

## Monitoring

FastAPI exposes `/metrics`. Prometheus records bootstrap phase, freshness, quality failures,
forecast completeness, rolling model metrics, drift, model aliases, pipeline failures and API
latency/errors. Alertmanager receives forecast, freshness, readiness, quality and performance
alerts. Grafana provisions system, bootstrap, data-quality, model-performance and forecast-explorer
dashboards.

## Testing and CI

```bash
make format
make lint
make typecheck
make test-unit
make test-integration
make test-e2e
```

The unit/contract/E2E suite is deterministic and performs no external HTTP calls. Infrastructure
tests require `WEATHER_RUN_INTEGRATION=1` plus PostgreSQL and MinIO. Coverage for domain,
application, feature, evaluation and decision logic is enforced at 80%. GitHub Actions performs
locked installation, Ruff, mypy, unit/contract/DAG tests, migrations, reduced integration, both
Docker image builds and a Compose smoke test. Full historical bootstrap and full replay are excluded
from CI.

## Repository structure

```text
src/weather_platform/
  domain/          business invariants and lifecycle decisions
  application/     use cases and ports
  features/        point-in-time feature contract
  modeling/        candidates, temporal evaluation, replay
  infrastructure/  PostgreSQL, MinIO, MLflow, providers
  api/ cli/        delivery interfaces
  entrypoints/     Airflow task dispatch
  monitoring/      metrics, drift and alert publishing
airflow/dags/      orchestration definitions
migrations/        Alembic schema
tests/             unit, contract, integration and E2E
```

## Limitations

- Open-Meteo reference actuals are not physical station observations.
- External archived forecasts are only valid where genuine issue-time archives exist.
- One location and one scheduled horizon are configured.
- LocalExecutor and local persistent volumes are intended for a single-machine demonstration.
- Prediction intervals are schema-ready but not calibrated in the initial implementation.

## Production improvements

Use managed PostgreSQL/object storage, encrypted secret management, TLS and SSO; run Airflow on a
distributed executor; add provider redundancy and station reconciliation; introduce a transactional
outbox for reload/alert events; calibrate uncertainty; add multi-location partitions, autoscaling,
backup/restore drills, retention policies, lineage catalog integration and progressive deployment
of serving artifacts.

Further details: [architecture](docs/architecture.md), [bootstrap](docs/bootstrap.md),
[data contract](docs/data-contract.md), [feature contract](docs/features.md),
[model card](docs/model-card.md), [operations](docs/operations.md) and
[analyst CSV contract](docs/analyst-forecast-csv.md).
