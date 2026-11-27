"""Structured JSON logging helpers for pipeline components and local development."""

from __future__ import annotations

import logging
import sys
from typing import Any

from pythonjsonlogger.json import JsonFormatter

_CONFIGURED_LOGGERS: set[str] = set()


class _StructuredFormatter(JsonFormatter):
    """JSON formatter that normalizes fields to match Cloud Logging's ingestion schema."""

    def add_fields(
        self,
        log_record: dict[str, Any],
        record: logging.LogRecord,
        message_dict: dict[str, Any],
    ) -> None:
        """Populate the JSON log record with normalized severity/logger/timestamp fields."""
        super().add_fields(log_record, record, message_dict)
        log_record["severity"] = record.levelname
        log_record["logger"] = record.name
        log_record["timestamp"] = self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S.%fZ")
        if record.exc_info:
            log_record["exc_info"] = self.formatException(record.exc_info)


def get_logger(
    name: str,
    *,
    level: int = logging.INFO,
    extra_fields: dict[str, Any] | None = None,
) -> logging.Logger | logging.LoggerAdapter[logging.Logger]:
    """Return a logger emitting single-line structured JSON to stdout.

    The resulting records are directly compatible with Google Cloud Logging's
    structured-logging ingestion when run inside a Vertex AI pipeline step or
    GCE/GKE/Cloud Run workload, and remain human-greppable JSON locally.

    Args:
        name: Logger name, typically ``__name__`` of the calling module.
        level: Minimum log level to emit. Defaults to ``logging.INFO``.
        extra_fields: Static key/value pairs merged into every record emitted
            by this logger (e.g. ``{"pipeline_name": "churn-model-v2"}``).

    Returns:
        A configured, idempotent ``logging.Logger`` instance.

    Example:
        >>> logger = get_logger(__name__, extra_fields={"component": "ingest"})
        >>> logger.info("Loaded %d rows", 1000)
    """
    logger = logging.getLogger(name)

    if name not in _CONFIGURED_LOGGERS:
        handler = logging.StreamHandler(stream=sys.stdout)
        formatter = _StructuredFormatter("%(timestamp)s %(severity)s %(name)s %(message)s")
        handler.setFormatter(formatter)
        logger.handlers = [handler]
        logger.propagate = False
        _CONFIGURED_LOGGERS.add(name)

    logger.setLevel(level)

    if extra_fields:
        return logging.LoggerAdapter(logger, extra_fields)

    return logger
