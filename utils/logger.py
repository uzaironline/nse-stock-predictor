"""
Structured logging with rotation for the trading system.

Provides separate loggers for:
  - system: General system events
  - trading: Trading signals and actions
  - errors: Errors and exceptions
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Resolve log directory relative to this file
LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

_FORMAT = "%(asctime)s | %(name)-12s | %(levelname)-8s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _make_handler(filepath: Path, level: int = logging.DEBUG) -> RotatingFileHandler:
    """Create a rotating file handler (10 MB per file, keep 5 backups)."""
    handler = RotatingFileHandler(
        filepath, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT))
    return handler


def _make_console_handler(level: int = logging.INFO) -> logging.StreamHandler:
    """Create a console handler for stdout."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATE_FORMAT))
    return handler


def get_logger(name: str, level: int = logging.DEBUG) -> logging.Logger:
    """
    Get or create a named logger with both file and console output.

    Args:
        name:  Logger name (e.g. "system", "trading", "errors").
        level: Minimum logging level.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(f"nse_predictor.{name}")

    # Avoid adding duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    # File handler — one file per logger name
    log_file = LOG_DIR / f"{name}.log"
    logger.addHandler(_make_handler(log_file, level))

    # Console handler — INFO and above
    logger.addHandler(_make_console_handler(logging.INFO))

    return logger


# Pre-configured loggers
system_logger = get_logger("system")
trading_logger = get_logger("trading")
error_logger = get_logger("errors")
