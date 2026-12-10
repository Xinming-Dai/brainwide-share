import logging
import os
import sys


def is_rank_0() -> bool:
    return os.environ.get("RANK", "0") == "0"


def get_local_rank() -> int:
    """LOCAL_RANK set by torchrun / accelerate launch; defaults to 0."""
    return int(os.environ.get("LOCAL_RANK", 0))


class _LogFilter(logging.Filter):
    def __init__(self, level):
        super().__init__()
        self.level = level

    def filter(self, record):
        return record.levelno >= self.level


def configure_logger() -> None:
    """Send INFO+ to stdout, ERROR+ to stderr, with a rank prefix."""
    rank = get_local_rank()
    fmt = f"[Rank {rank}] %(asctime)s %(levelname)s %(name)s - %(message)s"
    info_h = logging.StreamHandler(sys.stdout)
    info_h.addFilter(_LogFilter(logging.INFO))
    error_h = logging.StreamHandler(sys.stderr)
    error_h.addFilter(_LogFilter(logging.ERROR))
    logging.basicConfig(
        level=logging.DEBUG,
        format=fmt,
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[info_h, error_h],
        force=True,
    )
