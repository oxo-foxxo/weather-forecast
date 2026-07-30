# Bootstrap lifecycle

`make bootstrap` validates Docker, creates `.env` only when absent, starts infrastructure, applies
Alembic migrations, creates MinIO buckets, initializes Airflow metadata and records
`INFRASTRUCTURE_READY`. It does not download weather history or train a model.

The ML bootstrap will resume from persisted checkpoints and owns the remaining phases:

`HISTORY_INGESTED → DATA_VALIDATED → FEATURES_BUILT → MODELS_EVALUATED →
MODELS_REGISTERED → SERVING_READY`

Before `SERVING_READY`, `/health/live` remains healthy, `/health/ready` reports `not_ready`, and
forecast creation returns `503 ModelNotInitialized`.

Persistent reset is guarded:

```bash
CONFIRM=destroy-local-data make reset
```
