"""Logger setup.

Note: this module is anonml.utils.logging; inside it, `import logging` still
imports Python's standard library module (absolute import).
"""
from __future__ import annotations

import logging


def get_logger(name: str = "anonml", level: int = logging.INFO) -> logging.Logger:
    """Return a logger that prints 'time | level | message' to the terminal.

    Calling it several times does not add duplicated handlers.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
