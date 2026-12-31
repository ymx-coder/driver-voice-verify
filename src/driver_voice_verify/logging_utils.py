"""结构化脱敏日志工具。"""

from __future__ import annotations

import logging
import re

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9._\-]{8,}|api_key=[^&\s]+)",
    re.IGNORECASE,
)


class _RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return _SECRET_RE.sub("[REDACTED]", super().format(record))


def setup_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("driver_voice_verify")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            _RedactingFormatter(
                fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger
