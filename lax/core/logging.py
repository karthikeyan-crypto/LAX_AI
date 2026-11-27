"""Local rotating file logger setup for LAX processes."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from lax.core.config import LaxConfig


def setup_logger(process_name: str, config: LaxConfig, level: int = logging.INFO) -> logging.Logger:
    """Configure a local-only rotating file and console logger for a LAX process."""
    log_dir: Path = config.resolve_path(config.get("app", "log_dir", "data/logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file: Path = log_dir / f"lax_{process_name}.log"
    max_bytes: int = int(config.get("app", "log_max_bytes", 5 * 1024 * 1024))
    backup_count: int = int(config.get("app", "log_backup_count", 3))

    logger = logging.getLogger(f"lax.{process_name}")
    logger.setLevel(level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        filename=log_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger
