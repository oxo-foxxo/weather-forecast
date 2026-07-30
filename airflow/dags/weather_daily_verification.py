from weather_platform.entrypoints.dag_factory import sequential_dag

dag = sequential_dag(
    dag_id="weather_daily_verification",
    schedule="30 6 * * *",
    task_ids=(
        "resolve_completed_valid_date",
        "fetch_reference_actuals",
        "validate_reference_actuals",
        "calculate_daily_actual_targets",
        "retrieve_issued_model_forecast",
        "retrieve_issued_external_forecast",
        "evaluate_own_model",
        "evaluate_external_forecast",
        "evaluate_naive_baseline",
        "calculate_skill",
        "update_rolling_metrics",
        "calculate_drift",
        "evaluate_rollback_policy",
        "publish_metrics_and_alerts",
    ),
)
