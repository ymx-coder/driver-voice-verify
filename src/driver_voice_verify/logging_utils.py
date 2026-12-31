"""结构化脱敏日志工具（bug 36/41/51）。"""

from __future__ import annotations

import logging
import re

_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"}

_PATTERNS = [
    re.compile(r"(?i)(authorization\s*[:=]\s*)(?:bearer|basic|token)?\s*[A-Za-z0-9._~+/=-]{4,}"),
    re.compile(r"(?i)\b(bearer|basic|token)\s+[A-Za-z0-9._~+/=-]{4,}"),
    re.compile(r"(?i)([a-z][a-z0-9+.-]*://[^/\s:@]+:)[^/\s@]+(@)"),
    re.compile(
        r"(?i)([\"']?(?:api[_-]?key|access[_-]?token|auth[_-]?token|token|password|passwd|"
        r"secret|encryption[_-]?key)[\"']?\s*[:=]\s*[\"']?)[^\"'\s,&}]+"
    ),
    re.compile(r"sk-[A-Za-z0-9_\-]{8,}"),
]


def redact(text: str) -> str:
    out = text
    for pat in _PATTERNS:
        def _sub(m: re.Match[str]) -> str:
            head = m.group(1) if m.lastindex else ""
            tail = "@" if m.lastindex and m.lastindex >= 2 and m.group(2) == "@" else ""
            return head + "[REDACTED]" + tail

        out = pat.sub(_sub, out)
    return out


class _RedactingFormatter(logging.Formatter):
    """在既有 formatter 外层套脱敏，含异常堆栈（bug 36）。"""

    def __init__(self, inner: logging.Formatter | None = None, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._inner = inner

    def format(self, record: logging.LogRecord) -> str:
        text = self._inner.format(record) if self._inner is not None else super().format(record)
        return redact(text)


def _ensure_redacting_handler(logger: logging.Logger) -> None:
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            _RedactingFormatter(
                fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
        return
    for handler in logger.handlers:
        if not isinstance(handler.formatter, _RedactingFormatter):
            handler.setFormatter(_RedactingFormatter(inner=handler.formatter))


def setup_logging(level: str = "INFO", name: str | None = None) -> logging.Logger:
    normalized = str(level).strip().upper()
    if normalized not in _VALID_LEVELS:
        raise ValueError(f"非法日志级别: {level!r}，可选 {sorted(_VALID_LEVELS)}。")
    base = logging.getLogger("driver_voice_verify")
    base.propagate = False
    _ensure_redacting_handler(base)
    if name is None:
        base.setLevel(normalized)
        return base
    child = logging.getLogger(name)
    child.setLevel(normalized)
    return child

redact_secrets = redact
