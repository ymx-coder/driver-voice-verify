"""Settings and application logging must agree on supported aliases."""

import logging

import pytest

from driver_voice_verify.config import Settings
from driver_voice_verify.logging_utils import setup_logging


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("WARN", logging.WARNING),
        (" fatal ", logging.CRITICAL),
        ("info", logging.INFO),
    ],
)
def test_setting_log_alias_is_accepted_by_logger(name, expected):
    cfg = Settings(_env_file=None, log_level=name)
    logger = setup_logging(cfg.log_level, name="driver_voice_verify.app.alias_fixture")
    assert logger.getEffectiveLevel() == expected
