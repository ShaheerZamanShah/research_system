"""
app/utils/logger.py
Structured logging via Loguru with per-agent context binding.
"""

import sys
from loguru import logger

# Remove default handler
logger.remove()

# Pretty console handler
logger.add(
    sys.stdout,
    colorize=True,
    format=(
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{extra[agent]}</cyan> | "
        "{message}"
    ),
    level="DEBUG",
)

# File handler (rotate daily, keep 7 days)
logger.add(
    "logs/research_system_{time:YYYY-MM-DD}.log",
    rotation="00:00",
    retention="7 days",
    compression="gz",
    format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {extra[agent]} | {message}",
    level="INFO",
    enqueue=True,  # thread-safe
)


def get_logger(agent_name: str):
    """Return a logger pre-bound with the agent name."""
    return logger.bind(agent=agent_name)


# Convenience top-level logger
root_logger = get_logger("root")
