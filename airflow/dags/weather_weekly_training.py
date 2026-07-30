from weather_platform.entrypoints.dag_factory import sequential_dag

dag = sequential_dag(
    dag_id="weather_weekly_training",
    schedule="0 3 * * 0",
    task_ids=(
        "resolve_training_cutoff",
        "verify_minimum_history",
        "build_point_in_time_dataset",
        "persist_feature_snapshot",
        "calculate_dataset_fingerprint",
        "run_data_quality",
        "train_candidate_models",
        "run_time_series_backtesting",
        "log_runs",
        "register_challengers",
        "execute_promotion_gates",
        "promote_accepted_versions",
        "reload_serving",
        "publish_training_report",
    ),
)
