from types import SimpleNamespace
from unittest.mock import MagicMock

from mlflow import MlflowClient

from weather_platform.config.settings import MlflowSettings
from weather_platform.infrastructure.mlflow.performance import MlflowPerformanceReader
from weather_platform.modeling.types import TargetGroup


def test_reader_resolves_selection_evidence_and_syncs_refit_run() -> None:
    client = MagicMock(spec=MlflowClient)
    client.get_model_version_by_alias.return_value = SimpleNamespace(
        run_id="refit-run",
        version="3",
    )
    refit_run = SimpleNamespace(
        data=SimpleNamespace(
            tags={"selection_run_id": "selection-run"},
            params={"family": "hist_gradient_boosting"},
        )
    )
    selection_run = SimpleNamespace(
        data=SimpleNamespace(
            metrics={
                "holdout_temperature_score": 3.0,
                "holdout_mean_mae": 2.5,
                "naive_holdout_temperature_score": 6.0,
                "naive_holdout_mean_mae": 5.0,
            },
            params={
                "holdout_start": "2026-05-01",
                "holdout_end": "2026-07-29",
                "selected_family": "linear",
            },
        )
    )
    client.get_run.side_effect = lambda run_id: {
        "refit-run": refit_run,
        "selection-run": selection_run,
    }[run_id]
    reader = MlflowPerformanceReader(
        MlflowSettings(
            tracking_uri="http://mlflow:5000",
            registry_uri="http://mlflow:5000",
            s3_endpoint_url="http://minio:9000",
        ),
        client=client,
    )

    performance = reader.get(TargetGroup.TEMPERATURE)
    reader.sync_to_refit_run(performance)

    assert performance.family == "hist_gradient_boosting"
    assert performance.primary.model_value == 3.0
    assert performance.primary.baseline_value == 6.0
    assert performance.primary.relative_improvement_percent == 50.0
    client.log_metric.assert_any_call(
        "refit-run",
        "holdout_temperature_score",
        3.0,
    )
    client.log_metric.assert_any_call(
        "refit-run",
        "naive_holdout_temperature_score",
        6.0,
    )
    client.log_param.assert_any_call("refit-run", "selection_run_id", "selection-run")
    client.set_tag.assert_called_once_with(
        "refit-run",
        "performance_metrics_synced",
        "true",
    )
