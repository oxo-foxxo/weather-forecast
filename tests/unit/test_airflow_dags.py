from __future__ import annotations

import runpy
from itertools import pairwise
from pathlib import Path

import httpx
import pytest
from airflow.sdk import DAG

from weather_platform.config.settings import load_settings
from weather_platform.entrypoints import airflow_tasks
from weather_platform.entrypoints.airflow_tasks import _readiness

PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPECTED_TASKS = {
    "weather_initial_bootstrap": (
        "acquire_bootstrap_lock",
        "validate_environment",
        "resolve_date_boundaries",
        "inspect_checkpoints",
        "create_source_manifest",
        "download_historical_data",
        "persist_raw_responses",
        "normalize_hourly_data",
        "run_data_quality_checks",
        "calculate_daily_targets",
        "build_pre_holdout_features",
        "execute_expanding_window_model_selection",
        "execute_final_holdout_evaluation",
        "execute_operational_replay",
        "freeze_selected_configurations",
        "refit_on_all_eligible_data",
        "register_initial_model_versions",
        "execute_model_loading_tests",
        "assign_champion_aliases",
        "reload_api_models",
        "run_readiness_check",
        "persist_bootstrap_report",
        "release_lock",
    ),
    "weather_backfill": (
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
    "weather_daily_forecast": (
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
    "weather_daily_verification": (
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
    "weather_weekly_training": (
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
}


def test_bootstrap_readiness_checks_loaded_champions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    request = httpx.Request("GET", "http://weather-api:8000/v1/models/champions")
    response = httpx.Response(
        200,
        request=request,
        json=[
            {"target_group": target, "version": "1", "loaded": True}
            for target in ("temperature", "wind-gust", "condition")
        ],
    )
    monkeypatch.setattr(httpx, "get", lambda *args, **kwargs: response)

    assert _readiness(load_settings()) == {"ready": True}


def test_completed_checkpoint_is_not_persisted_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "test")
    monkeypatch.setattr(airflow_tasks, "_checkpoint_exists", lambda *args, **kwargs: True)

    airflow_tasks._record_step(
        dag_id="weather_initial_bootstrap",
        step="reload_api_models",
    )


@pytest.mark.parametrize(("dag_id", "task_ids"), EXPECTED_TASKS.items())
def test_dag_imports_without_network_and_has_linear_dependencies(
    dag_id: str,
    task_ids: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_network(*args: object, **kwargs: object) -> None:
        raise AssertionError((args, kwargs))

    monkeypatch.setattr(httpx, "get", unexpected_network)
    monkeypatch.setattr(httpx, "post", unexpected_network)
    namespace = runpy.run_path(str(PROJECT_ROOT / "airflow" / "dags" / f"{dag_id}.py"))

    dag = namespace["dag"]
    assert isinstance(dag, DAG)
    assert dag.dag_id == dag_id
    assert tuple(dag.task_ids) == task_ids
    assert str(dag.timezone) == "Europe/Moscow"
    for current, following in pairwise(task_ids):
        assert dag.get_task(current).downstream_task_ids == {following}


def test_dag_schedules() -> None:
    forecast = runpy.run_path(str(PROJECT_ROOT / "airflow" / "dags" / "weather_daily_forecast.py"))[
        "dag"
    ]
    verification = runpy.run_path(
        str(PROJECT_ROOT / "airflow" / "dags" / "weather_daily_verification.py")
    )["dag"]
    weekly = runpy.run_path(str(PROJECT_ROOT / "airflow" / "dags" / "weather_weekly_training.py"))[
        "dag"
    ]

    assert "30 18 * * *" in repr(forecast.timetable)
    assert "30 6 * * *" in repr(verification.timetable)
    assert "0 3 * * 0" in repr(weekly.timetable)
