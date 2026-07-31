from __future__ import annotations

from datetime import datetime
from pathlib import Path


def log_line(message: str, log_path: Path | str = Path("log/log.txt")) -> None:
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8", errors="ignore") as handle:
        handle.write(f"[{timestamp}] {message}\n")
