"""Structured logging: JSON lines to the stage log file, readable text on stderr."""

from __future__ import annotations

import json
import logging
import sys

LOGGER_NAME = "srme"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
               "level": record.levelname, "logger": record.name,
               "msg": record.getMessage()}
        extra = getattr(record, "fields", None)
        if extra:
            out.update(extra)
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        s = f"[{record.levelname[0]}] {record.name}: {record.getMessage()}"
        extra = getattr(record, "fields", None)
        if extra:
            s += "  " + " ".join(f"{k}={v}" for k, v in extra.items())
        return s


def get(name: str | None = None) -> logging.Logger:
    return logging.getLogger(LOGGER_NAME if name is None else f"{LOGGER_NAME}.{name}")


def setup_console(level=logging.INFO) -> None:
    root = logging.getLogger(LOGGER_NAME)
    root.setLevel(level)
    if not any(getattr(h, "_srme_console", False) for h in root.handlers):
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(TextFormatter())
        h._srme_console = True
        h.setLevel(level)
        root.addHandler(h)


def add_file(path) -> logging.Handler:
    h = logging.FileHandler(path)
    h.setFormatter(JsonFormatter())
    logging.getLogger(LOGGER_NAME).addHandler(h)
    logging.getLogger(LOGGER_NAME).setLevel(logging.DEBUG)
    return h


def kv(logger: logging.Logger, msg: str, level=logging.INFO, **fields) -> None:
    """Log a message with structured key/value fields."""
    logger.log(level, msg, extra={"fields": fields})
