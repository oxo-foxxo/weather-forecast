from weather_platform.entrypoints.dag_factory import sequential_dag

dag = sequential_dag(
    dag_id="weather_backfill",
    schedule=None,
    task_ids=(
        "validate_dates",
        "create_manifest",
        "fetch_chunks",
        "persist_raw_data",
        "normalize",
        "validate",
        "upsert_curated_rows",
        "build_daily_targets",
        "produce_report",
    ),
)
