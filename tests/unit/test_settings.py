from pathlib import Path

import pytest
from pydantic import ValidationError

from weather_platform.config import AppSettings, load_settings
from weather_platform.config import settings as settings_module


def test_base_configuration_matches_moscow_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "base")
    settings = load_settings()
    assert settings.location.id == "moscow"
    assert settings.location.timezone == "Europe/Moscow"
    assert settings.forecast.issue_hour == 18
    assert settings.forecast.issue_minute == 30
    assert settings.features.lags_hours[-1] == 672
    assert settings.features.rolling_windows_hours[-1] == 720


def test_environment_overrides_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "base")
    monkeypatch.setenv("WEATHER_FORECAST__HOLDOUT_DAYS", "400")
    assert load_settings().forecast.holdout_days == 400


def test_cli_override_has_highest_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "base")
    monkeypatch.setenv("WEATHER_ENVIRONMENT", "from-env")
    assert load_settings(environment="from-cli").environment == "from-cli"


def test_unknown_profile_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "absent")
    with pytest.raises(ValueError, match="does not exist"):
        AppSettings()


def test_preferred_history_cannot_be_shorter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    base = (settings_module.PROJECT_ROOT / "config" / "base.yaml").read_text()
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "base.yaml").write_text(base)
    (config_dir / "invalid.yaml").write_text(
        "forecast:\n  minimum_history_years: 6\n  preferred_history_years: 4\n"
    )
    monkeypatch.setattr(settings_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("WEATHER_CONFIG_PROFILE", "invalid")
    with pytest.raises(ValidationError, match="preferred_history_years"):
        AppSettings()
