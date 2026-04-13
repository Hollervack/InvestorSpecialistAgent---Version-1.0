import logging
import os
from src.utils.config import get


def get_logger(name: str) -> logging.Logger:
    """
    Devuelve un logger configurado con handlers de consola y fichero.
    La primera llamada inicializa el sistema de logging globalmente.
    """
    logger = logging.getLogger(name)

    if logger.handlers:
        return logger

    log_cfg = get("logging")
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    fmt = log_cfg.get("format", "%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    datefmt = log_cfg.get("date_format", "%Y-%m-%d %H:%M:%S")
    log_file = log_cfg.get("file", "logs/agent.log")

    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    formatter = logging.Formatter(fmt, datefmt=datefmt)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)

    logger.setLevel(level)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger
