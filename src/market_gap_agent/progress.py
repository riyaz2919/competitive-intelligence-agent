from __future__ import annotations

import logging
import sys
from typing import TextIO

LOGGER_NAME = "market_gap_agent.progress"
_HANDLER_MARKER = "_market_gap_agent_progress"


def get_progress_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def configure_progress_logging(stream: TextIO | None = None) -> logging.Logger:
    """Configure concise user-facing progress logs without enabling dependency debug logs."""
    logger = get_progress_logger()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(getattr(handler, _HANDLER_MARKER, False) for handler in logger.handlers):
        handler = logging.StreamHandler(stream or sys.stdout)
        setattr(handler, _HANDLER_MARKER, True)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(levelname)s | [agent] %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    return logger
