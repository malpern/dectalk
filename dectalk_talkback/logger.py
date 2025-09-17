import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

_configured = {}


def _log_dir() -> Path:
    p = Path(os.getcwd()) / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_logger(name: str) -> logging.Logger:
    global _configured
    if name in _configured:
        return _configured[name]

    level = os.getenv("DECTALK_TALKBACK_LOG_LEVEL", "INFO").upper()
    level_num = getattr(logging, level, logging.INFO)

    log = logging.getLogger(f"dectalk.{name}")
    log.setLevel(level_num)
    log.propagate = False

    log_dir = _log_dir()
    file_path = log_dir / f"{name}.log"
    handler = RotatingFileHandler(file_path, maxBytes=5 * 1024 * 1024, backupCount=3)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    handler.setFormatter(fmt)
    log.addHandler(handler)

    # Optional console debug
    if os.getenv("DECTALK_TALKBACK_DEBUG", ""): 
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        sh.setLevel(logging.DEBUG)
        log.addHandler(sh)

    _configured[name] = log
    return log


def write_bytes(path: os.PathLike | str, data: bytes) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(data)

