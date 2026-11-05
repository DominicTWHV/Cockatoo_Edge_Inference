import os
import sys
import logging
import zipfile
import threading
import logging.handlers

from enum import IntEnum
from pathlib import Path
from datetime import datetime, timedelta

from core.registry.colors import bcolors
from core.registry.logging import LoggerConfigs

CONSOLE_COLORS = sys.stderr.isatty()

class LEVEL(IntEnum):
    DEBUG = logging.DEBUG
    INFO = logging.INFO
    WARNING = logging.WARNING
    ERROR = logging.ERROR
    CRITICAL = logging.CRITICAL

class LoggingFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: bcolors.gray + bcolors.bold,
        logging.INFO: bcolors.blue + bcolors.bold,
        logging.WARNING: bcolors.yellow + bcolors.bold,
        logging.ERROR: bcolors.red,
        logging.CRITICAL: bcolors.red + bcolors.bold,
    }

    def __init__(self, name_color: str | None = None):
        super().__init__()
        self.name_color = name_color or bcolors.green + bcolors.bold
        self._formatters: dict[int, logging.Formatter] = {}

    def format(self, record):
        formatter = self._formatters.get(record.levelno)
        if formatter is None:
            level_color = self.COLORS.get(record.levelno, bcolors.reset)
            fmt = (f"{bcolors.black}{bcolors.bold}{{asctime}}{bcolors.reset} "
                   f"{level_color}{{levelname:<8}}{bcolors.reset} "
                   f"{self.name_color}{{name}}{bcolors.reset} {{message}}")
            formatter = logging.Formatter(fmt, "%Y-%m-%d %H:%M:%S", style="{")
            self._formatters[record.levelno] = formatter

        return formatter.format(record)

FILE_FORMATTER = logging.Formatter(
    "[{asctime}] [{levelname:<8}] {name}: {message}", "%Y-%m-%d %H:%M:%S", style="{"
)

_ZIP_LOCK = threading.Lock()

class DailyZipRotatingHandler(logging.handlers.TimedRotatingFileHandler):

    SEP = "::"

    def __init__(self, path: Path) -> None:
        super().__init__(path, when=LoggerConfigs.rotate_when, backupCount=0, encoding="utf-8", delay=True)
        self.setFormatter(FILE_FORMATTER)

    def rotation_filename(self, default_name: str) -> str:

        stamp = default_name[len(self.baseFilename) + 1:]
        archive = LoggerConfigs.zip_dir / f"{LoggerConfigs.archive_name}.{stamp}.zip"
        return f"{archive}{self.SEP}{Path(self.baseFilename).name}"

    def rotate(self, source: str, dest: str) -> None:
        archive, _, member = dest.rpartition(self.SEP)

        try:
            LoggerConfigs.zip_dir.mkdir(parents=True, exist_ok=True)
            with _ZIP_LOCK, zipfile.ZipFile(archive, "a", zipfile.ZIP_DEFLATED) as zf:
                zf.write(source, arcname=_unique_member(zf, member))

            os.remove(source)

        except Exception:

            if os.path.exists(source):
                fallback = LoggerConfigs.zip_dir / f"{Path(archive).stem}.{member}"
                n = 1

                while fallback.exists():
                    fallback = LoggerConfigs.zip_dir / f"{Path(archive).stem}.{n}.{member}"
                    n += 1

                os.replace(source, fallback)

def _unique_member(zf: zipfile.ZipFile, member: str) -> str:
    names = set(zf.namelist())

    if member not in names:
        return member
    
    stem, ext = os.path.splitext(member)
    n = 1

    while f"{stem}.{n}{ext}" in names:
        n += 1

    return f"{stem}.{n}{ext}"


_FILE_HANDLERS: dict[Path, DailyZipRotatingHandler] = {}
_LOGGER_NAMES: set[str] = set()

def setup_logger(name: str, level: int = LEVEL.INFO, name_color: str | None = None, file_name: str | None = None) -> logging.Logger:

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    _LOGGER_NAMES.add(name)

    if CONSOLE_COLORS:
        console = logging.StreamHandler()
        console.setFormatter(LoggingFormatter(name_color))
        logger.addHandler(console)

    LoggerConfigs.log_dir.mkdir(parents=True, exist_ok=True)
    path = LoggerConfigs.log_dir / (file_name or f"{name.rsplit('.', 1)[-1]}.log")
    handler = _FILE_HANDLERS.get(path)

    if handler is None:
        handler = _FILE_HANDLERS[path] = DailyZipRotatingHandler(path)

    logger.addHandler(handler)
    return logger

def set_all_levels(level: str | int) -> None:
    resolved = getattr(logging, str(level).upper(), logging.INFO) if isinstance(level, str) else level
    for name in _LOGGER_NAMES:
        logging.getLogger(name).setLevel(resolved)

def purge_old_logs(retention_days: int = LoggerConfigs.retention_days) -> int:

    if not LoggerConfigs.zip_dir.exists():
        return 0
    
    cutoff = (datetime.now() - timedelta(days=retention_days)).timestamp()
    removed = 0

    for f in [*LoggerConfigs.zip_dir.glob("*.zip"), *LoggerConfigs.zip_dir.glob("*.log")]:
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
                removed += 1

        except OSError:
            continue

    return removed

main_logger = setup_logger("cockatoo.main", level=LEVEL.INFO, name_color=bcolors.cyan, file_name="cockatoo.log")
request_logger = setup_logger("cockatoo.requests", level=LEVEL.INFO, name_color=bcolors.magenta, file_name="requests.log")