from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow.sdk import DAG, task

from weather_platform.entrypoints.airflow_tasks import run_airflow_step


@task
def execute_step(dag_id: str, step: str) -> dict[str, str | int | bool]:
    return run_airflow_step(dag_id=dag_id, step=step)


def sequential_dag(
    *,
    dag_id: str,
    schedule: str | None,
    task_ids: tuple[str, ...],
) -> DAG:
    with DAG(
        dag_id=dag_id,
        schedule=schedule,
        start_date=pendulum.datetime(2026, 1, 1, tz="Europe/Moscow"),
        catchup=False,
        max_active_runs=1,
        default_args={
            "owner": "weather-platform",
            "retries": 3,
            "retry_delay": timedelta(minutes=5),
        },
        tags=["moscow-weather"],
    ) as dag:
        previous = None
        for task_id in task_ids:
            current = execute_step.override(task_id=task_id)(dag_id, task_id)
            if previous is not None:
                previous >> current
            previous = current
    return dag
