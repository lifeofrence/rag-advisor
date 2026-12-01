from __future__ import annotations

import csv
from datetime import datetime

from src.logger import FIELDNAMES, log_interaction


def test_log_contains_only_approved_fields(tmp_path):
    path = tmp_path / "logs.csv"
    sources = [
        {"source": "handbook.pdf", "page": 3, "score": 0.88},
        {"source": "handbook.pdf", "page": 3, "score": 0.41},
        {"source": "calendar.pdf", "page": 9, "score": 0.61},
    ]

    log_interaction("When is graduation?", 1.23456, False, sources, path=path)

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    assert reader.fieldnames == FIELDNAMES
    assert FIELDNAMES == [
        "timestamp",
        "question",
        "response_time_seconds",
        "refused",
        "sources",
    ]
    assert set(rows[0].keys()) == set(FIELDNAMES)
    assert rows[0]["question"] == "When is graduation?"
    assert rows[0]["response_time_seconds"] == "1.2346"
    assert rows[0]["refused"] == "false"
    assert rows[0]["sources"] == "handbook.pdf p.3; calendar.pdf p.9"
    assert rows[0]["timestamp"].endswith("Z")
    datetime.fromisoformat(rows[0]["timestamp"].replace("Z", "+00:00"))


def test_refusal_is_logged_without_sources(tmp_path):
    path = tmp_path / "logs.csv"
    log_interaction("Unknown question", 0.01, True, [], path=path)

    with path.open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))

    assert row["refused"] == "true"
    assert row["sources"] == ""
