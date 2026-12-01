"""Minimal CSV interaction logging.

The log intentionally contains only the five approved fields:
timestamp, question, response_time_seconds, refused, sources.
No IP addresses, user IDs, sessions, or other personal data are recorded.
"""

from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

from . import config

FIELDNAMES = [
    "timestamp",
    "question",
    "response_time_seconds",
    "refused",
    "sources",
]

_LOCK = threading.Lock()


def _format_sources(sources: Optional[Iterable[Union[Dict[str, Any], str]]]) -> str:
    if not sources:
        return ""
    formatted: List[str] = []
    seen = set()
    for item in sources:
        if isinstance(item, dict):
            source = str(item.get("source", "")).strip()
            page = item.get("page")
            label = "{} p.{}".format(source, page) if page is not None else source
        else:
            label = str(item).strip()
        if label and label not in seen:
            seen.add(label)
            formatted.append(label)
    return "; ".join(formatted)


def log_interaction(
    question: str,
    response_time_seconds: float,
    refused: bool,
    sources: Optional[Iterable[Union[Dict[str, Any], str]]] = None,
    path: Optional[Union[str, Path]] = None,
) -> None:
    """Append one interaction to the CSV log.

    ``path`` is injectable for tests; production uses ``config.LOG_PATH``.
    """
    target = Path(path) if path is not None else config.LOG_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    row = {
        "timestamp": timestamp,
        "question": question,
        "response_time_seconds": round(float(response_time_seconds), 4),
        "refused": "true" if refused else "false",
        "sources": _format_sources(sources),
    }

    with _LOCK:
        is_new = not target.exists() or target.stat().st_size == 0
        with target.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
            if is_new:
                writer.writeheader()
            writer.writerow(row)
