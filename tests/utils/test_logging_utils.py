"""Tests for structured JSON logging helpers."""

from __future__ import annotations

import json
import logging

from sfl_vertex_pipelines.utils.logging_utils import get_logger


class TestGetLogger:
    def test_returns_plain_logger_without_extra_fields(self) -> None:
        logger = get_logger("test.plain.logger")
        assert isinstance(logger, logging.Logger)

    def test_returns_adapter_with_extra_fields(self) -> None:
        logger = get_logger("test.adapter.logger", extra_fields={"component": "ingest"})
        assert isinstance(logger, logging.LoggerAdapter)

    def test_emits_valid_json(self, capsys) -> None:  # type: ignore[no-untyped-def]
        logger = get_logger("test.json.logger")
        logger.info("hello %s", "world")
        captured = capsys.readouterr()
        record = json.loads(captured.out.strip().splitlines()[-1])
        assert record["message"] == "hello world"
        assert record["severity"] == "INFO"
        assert record["logger"] == "test.json.logger"

    def test_idempotent_handler_setup(self) -> None:
        logger_a = get_logger("test.idempotent.logger")
        logger_b = get_logger("test.idempotent.logger")
        assert len(logger_a.handlers) == 1
        assert logger_a is logger_b
