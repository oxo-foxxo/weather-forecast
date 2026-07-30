# Verification report

## System layout

The platform is a layered modular monolith with domain, application, infrastructure and delivery
boundaries. PostgreSQL stores operational state, MinIO stores immutable raw, curated, feature,
report and MLflow artifacts, MLflow provides tracking and Model Registry, Airflow uses
LocalExecutor, FastAPI and Typer provide serving interfaces, and Prometheus, Alertmanager and
Grafana provide observability.

The Compose stack contains PostgreSQL, MinIO and bucket initialization, MLflow, Airflow API server,
scheduler and DAG processor, the weather API, Prometheus, Alertmanager and Grafana. MLflow uses a
dedicated PostgreSQL database and `psycopg2`; the application uses `psycopg3`.

## DAGs and model lifecycle

The five DAGs are:

- `weather_initial_bootstrap`;
- `weather_backfill`;
- `weather_daily_forecast`;
- `weather_daily_verification`;
- `weather_weekly_training`.

The Registry contracts and verified champions are:

| Target | Registered model | Champion | Refit run | Selected family |
| --- | --- | ---: | --- | --- |
| Temperature | `moscow-weather-temperature` | 3 | `7e8ef1da3a8b4b59bc7bf88a1d9b2490` | histogram gradient boosting |
| Wind gust | `moscow-weather-wind-gust` | 1 | `72f3f2d089444e5cb1fed9939a385d7b` | linear |
| Condition | `moscow-weather-condition` | 1 | `43022cd736d745fc921d933f5f93277e` | linear |

The models support `champion`, `challenger` and `previous_champion` aliases. Temperature versions
1 and 2 remain as rejected audit records from real bootstrap gate failures; version 3 passed model
loading, signature, deterministic sklearn/pyfunc inference and serving reload checks.

Selection runs linked to the current champions:

- temperature: `b7d1dbe10b7f41f497a3eab5278a941e`;
- wind gust: `f864d2d7407046c7bd33478395f89998`;
- condition: `a1b2367065294601b23d7c57363d522b`.

Fast operational replay runs:

- temperature: `ccf50524c87a430b86215bb95130c7b9`;
- wind gust: `71720304afed465d910dd87912a3e5b8`;
- condition: `217243c338fc4b1d85fba3f38ea1c5e8`.

## Bootstrap and actual boundaries

The verified demo bootstrap run is `1b3bbc28-ba71-4095-9953-0986d61cdf78`. It completed with
`SUCCEEDED` and `SERVING_READY`. Its immutable report is stored at
`s3://weather-reports/bootstrap/1b3bbc28-ba71-4095-9953-0986d61cdf78/report.json`.

Actual demo boundaries:

- configured Moscow history: `2022-01-01` through `2026-07-29`;
- provider UTC coverage includes `2021-12-31` for the first Moscow local-day boundary;
- persisted hourly observations: 40,130;
- daily targets: 1,671;
- eligible feature/evaluation interval starts on `2022-01-10`;
- untouched final holdout: `2026-05-01` through `2026-07-29`;
- issue cutoff: `18:30 Europe/Moscow`;
- first verified forecast valid date: `2026-07-31`.

The configured full history profile starts at `2018-01-01` and derives its holdout dynamically
from the last complete Moscow day. The reduced demo profile was used for executable acceptance to
keep the bootstrap bounded while preserving the same contracts and lifecycle.

Primary holdout evidence:

| Target | Candidate | Naive baseline |
| --- | ---: | ---: |
| Temperature weighted score, lower is better | 3.6264 | 6.1915 |
| Wind-gust MAE, lower is better | 2.2293 | 2.7067 |
| Condition balanced accuracy, higher is better | 0.3869 | 0.2762 |

Open-Meteo Archive returned visibility as unavailable for this history. The contract persists it
as null, raises a warning-level availability result and excludes it from model features instead of
fabricating zero values.

## Serving evidence

After bootstrap, `/health/ready` returned `healthy` with phase `SERVING_READY`. The CLI created
forecast run `7e7a7e26-dfdb-5e05-a95c-ae68eb75823b`; `/v1/forecasts/latest` returned the same
forecast, valid for `2026-07-31`, with champion identities `3`, `1` and `1`.

The post-bootstrap CLI verification refreshed 48 provider rows, accepted the 26 observations
available at the issue cutoff and created the D+1 forecast without treating the unfinished day as
a 48-hour quality failure. A historical forecast for `2026-07-29` was evaluated into five target
rows and `forecast compare` returned prediction, actual, error and model lineage for every target.
All three current champion refit runs were synchronized with their holdout and naive-baseline
metrics.

PostgreSQL counts at the latest local verification were:

- one bootstrap run;
- 40,130 hourly observations;
- 1,671 daily actual rows;
- six forecast runs and 30 normalized target forecast rows;
- five model lifecycle decisions.

MinIO contained 26 raw objects, 80 curated objects, six feature snapshots, three reports and 86
MLflow artifact objects at verification time.

## Verification commands

The implementation was exercised with:

```text
make bootstrap
weatherctl bootstrap run
weatherctl bootstrap status --json
weatherctl forecast create --json
weatherctl models performance
weatherctl models sync-performance --json
weatherctl forecast compare --json
ruff format --check .
ruff check .
mypy
pytest tests/unit tests/contract tests/e2e --cov ... --cov-fail-under=80
pytest tests/integration
actionlint .github/workflows/ci.yml
bash -n scripts/*.sh
docker compose config --quiet
docker build --target airflow .
./scripts/ci-compose-smoke.sh
```

Results:

- Ruff formatting and lint: passed;
- strict mypy: no issues in 144 source files;
- unit, contract and fixture E2E tests: 132 passed;
- branch coverage: 81.96%, required minimum 80%;
- real PostgreSQL/MinIO integration test: 1 passed;
- GitHub Actions `actionlint`: passed;
- runtime and Airflow image builds: passed;
- all five Airflow DAGs discovered with no import errors;
- isolated full core Compose smoke, migrations, infrastructure bootstrap and cold-start checks:
  passed;
- Prometheus and Alertmanager health checks: passed;
- Prometheus scrape targets `prometheus` and `weather-api`: up;
- Grafana database health and dashboard provisioning container health: passed;
- cold start: liveness healthy, readiness false and structured `ModelNotInitialized`;
- completed ML bootstrap: readiness healthy without rebuilding the service topology.

The smoke script uses a separate Compose project and removes only its temporary volumes. The demo
bootstrap data and Registry artifacts are preserved.

## Known limitations

The current configuration covers Moscow, one daily horizon, Open-Meteo reference actuals, Airflow
LocalExecutor and local persistent volumes. It has no frontend, distributed executor, multi-city
partitioning, online feature store or calibrated prediction intervals.
Reference actuals may be model-derived rather than station measurements, rare or extreme classes
may be weak, and external issue-time forecast history can be shorter than the reference history.
The condition model improved balanced accuracy but its holdout log loss remains weak, so its
probabilities must not be interpreted as calibrated meteorological confidence.

This is not an official meteorological forecast. The platform is validated only for Moscow and
performance elsewhere is unknown.

The complete source file list is maintained in [file-manifest.md](file-manifest.md).
