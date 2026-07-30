from weather_platform.entrypoints.airflow_tasks import INITIAL_BOOTSTRAP_STEPS
from weather_platform.entrypoints.dag_factory import sequential_dag

dag = sequential_dag(
    dag_id="weather_initial_bootstrap",
    schedule=None,
    task_ids=INITIAL_BOOTSTRAP_STEPS,
)
