from pathlib import Path

class LoggerConfigs:
    log_dir = Path.cwd() / "logs"
    zip_dir = log_dir / "zips"
    archive_name = "cockatoo"           #-> logs/zips/cockatoo.<date>.zip
    rotate_when = "midnight"
    retention_days = 30