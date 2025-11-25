import logging
import sys
from typing import Optional

_LOGGERS = {}

def init_logger(name: str = "AscendOCR",
                level: int = logging.DEBUG,
                stream: Optional[sys.stdout.__class__] = None) -> logging.Logger:
    """初始化一个带格式的 logger，全局复用，避免重复 handler。"""
    if name in _LOGGERS:
        return _LOGGERS[name]

    logger = logging.getLogger(name)
    logger.setLevel(level)

    if stream is None:
        stream = sys.stdout

    handler = logging.StreamHandler(stream)
    fmt = logging.Formatter(
        fmt='[%(asctime)s][%(levelname)s][%(name)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(fmt)

    # 避免重复添加 handler
    if not logger.handlers:
        logger.addHandler(handler)
    logger.propagate = False

    _LOGGERS[name] = logger
    return logger
