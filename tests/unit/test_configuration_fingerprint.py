from weather_platform.infrastructure.database.bootstrap_repository import (
    configuration_fingerprint,
)


def test_configuration_fingerprint_is_deterministic() -> None:
    assert configuration_fingerprint('{"profile":"demo"}') == configuration_fingerprint(
        '{"profile":"demo"}'
    )


def test_configuration_fingerprint_changes_with_configuration() -> None:
    assert configuration_fingerprint("demo") != configuration_fingerprint("local")
