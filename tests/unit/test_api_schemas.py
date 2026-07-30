import pytest
from pydantic import ValidationError

from weather_platform.api.schemas import CreateForecastRequest


def test_forecast_request_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        CreateForecastRequest.model_validate({"unknown": "value"})


def test_forecast_request_rejects_short_idempotency_key() -> None:
    with pytest.raises(ValidationError):
        CreateForecastRequest(idempotency_key="short")
