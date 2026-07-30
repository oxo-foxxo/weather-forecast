from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram


class WeatherMetrics:
    def __init__(self) -> None:
        self.bootstrap_phase = Gauge(
            "weather_bootstrap_phase",
            "Current bootstrap phase encoded as an ordinal",
        )
        self.bootstrap_phase_transition_timestamp = Gauge(
            "weather_bootstrap_phase_transition_timestamp",
            "Unix timestamp of the latest bootstrap phase transition",
        )
        self.bootstrap_failures = Counter(
            "weather_bootstrap_failure",
            "Bootstrap failures",
            ["phase"],
        )
        self.data_freshness_seconds = Gauge(
            "weather_data_freshness_seconds",
            "Age of the latest eligible weather observation",
        )
        self.data_missing_ratio = Gauge(
            "weather_data_missing_ratio",
            "Missing ratio in the current data interval",
        )
        self.data_quality_failures = Counter(
            "weather_data_quality_failed_checks",
            "Failed data-quality checks",
            ["severity"],
        )
        self.forecast_created_timestamp = Gauge(
            "weather_forecast_created_timestamp",
            "Unix timestamp of the latest complete forecast",
        )
        self.forecast_missing_targets = Gauge(
            "weather_forecast_missing_targets",
            "Number of missing targets in the latest forecast",
        )
        self.verification_timestamp = Gauge(
            "weather_verification_timestamp",
            "Unix timestamp of the latest completed verification",
        )
        self.temperature_mae = Gauge(
            "weather_temperature_mae",
            "Rolling temperature MAE",
            ["window", "target"],
        )
        self.temperature_rmse = Gauge(
            "weather_temperature_rmse",
            "Rolling temperature RMSE",
            ["window", "target"],
        )
        self.wind_gust_mae = Gauge(
            "weather_wind_gust_mae",
            "Rolling wind-gust MAE",
            ["window"],
        )
        self.wind_gust_rmse = Gauge(
            "weather_wind_gust_rmse",
            "Rolling wind-gust RMSE",
            ["window"],
        )
        self.condition_f1_macro = Gauge(
            "weather_condition_f1_macro",
            "Rolling weather-condition macro F1",
            ["window"],
        )
        self.condition_log_loss = Gauge(
            "weather_condition_log_loss",
            "Rolling weather-condition log loss",
            ["window"],
        )
        self.external_forecast_skill = Gauge(
            "weather_external_forecast_skill",
            "Forecast skill against the external benchmark",
            ["target_group", "window"],
        )
        self.feature_psi = Gauge(
            "weather_feature_psi",
            "Feature population stability index",
            ["feature"],
        )
        self.prediction_drift = Gauge(
            "weather_prediction_drift",
            "Prediction distribution drift score",
            ["target_group"],
        )
        self.model_info = Gauge(
            "weather_model_info",
            "Loaded model identity",
            ["target_group", "model", "version"],
        )
        self.model_promotions = Counter(
            "weather_model_promotion",
            "Model promotions",
            ["target_group", "decision"],
        )
        self.model_rollbacks = Counter(
            "weather_model_rollback",
            "Model rollbacks",
            ["target_group", "decision"],
        )
        self.pipeline_failures = Counter(
            "weather_pipeline_failure",
            "Pipeline failures",
            ["pipeline", "step"],
        )
        self.api_requests = Counter(
            "weather_api_requests",
            "API requests",
            ["method", "route", "status"],
        )
        self.api_request_duration = Histogram(
            "weather_api_request_duration_seconds",
            "API request duration",
            ["method", "route"],
            buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
        )
        self.api_errors = Counter(
            "weather_api_errors",
            "API error responses",
            ["code"],
        )
        self.api_ready = Gauge(
            "weather_api_ready",
            "Whether all champion models are loaded and the bootstrap is serving-ready",
        )


METRICS = WeatherMetrics()
