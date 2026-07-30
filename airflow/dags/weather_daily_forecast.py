from weather_platform.entrypoints.dag_factory import sequential_dag

dag = sequential_dag(
    dag_id="weather_daily_forecast",
    schedule="30 18 * * *",
    task_ids=(
        "resolve_issue_time_and_valid_date",
        "verify_champion_readiness",
        "fetch_latest_actual_data",
        "persist_raw_response",
        "normalize_and_validate_freshness",
        "persist_curated_observations",
        "fetch_and_persist_external_forecast",
        "build_point_in_time_features",
        "validate_feature_contract",
        "load_champion_models",
        "predict_all_targets",
        "atomically_persist_complete_forecast",
        "publish_metrics",
        "verify_forecast_completeness",
    ),
)
