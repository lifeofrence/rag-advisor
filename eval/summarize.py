"""Summarise evaluation results without auto-grading answers.

Creates ``eval/grading.csv`` with blank manual grading columns and prints
Markdown tables suitable for pasting into a report.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, DefaultDict, Dict, Iterable, List, Optional, Sequence, Tuple

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config

RESULT_FIELDS = {"id", "mode", "answer", "sources", "seconds", "refused"}
GOLD_FIELDS = {"id", "category", "question", "reference_answer", "source_page"}
GRADE_FIELDS = ["correct", "partly", "incorrect"]
GRADING_FIELDS = [
    "id",
    "category",
    "question",
    "reference_answer",
    "source_page",
    "mode",
    "answer",
    "sources",
    "seconds",
    "refused",
] + GRADE_FIELDS
TRUE_VALUES = {"1", "x", "yes", "true", "y", "correct", "✓", "✔"}


def _read_csv_with_fields(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), [dict(row) for row in reader]


def _is_marked(value: Any) -> bool:
    return str(value or "").strip().casefold() in TRUE_VALUES


def _p95(values: List[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, int(math.ceil(0.95 * len(ordered))))
    return ordered[min(len(ordered) - 1, rank - 1)]


def _fmt(value: Optional[float]) -> str:
    return "—" if value is None else "{:.3f}".format(value)


def _cell(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


def _markdown_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    lines = [
        "| " + " | ".join(_cell(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    return "\n".join(lines)


def _load_gold(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.exists():
        return {}
    fields, rows = _read_csv_with_fields(path)
    missing = GOLD_FIELDS - set(fields)
    if missing:
        raise ValueError("Gold file is missing columns: {}".format(", ".join(sorted(missing))))
    gold: Dict[str, Dict[str, str]] = {}
    for index, row in enumerate(rows, start=1):
        key = str(row.get("id", "")).strip() or str(index)
        gold[key] = dict(row)
    return gold


def _load_existing_grades(path: Path) -> Dict[Tuple[str, str], Dict[str, str]]:
    if not path.exists():
        return {}
    fields, rows = _read_csv_with_fields(path)
    if not set(GRADE_FIELDS).issubset(fields):
        return {}
    grades: Dict[Tuple[str, str], Dict[str, str]] = {}
    for row in rows:
        key = (str(row.get("id", "")).strip(), str(row.get("mode", "")).strip())
        grades[key] = {field: row.get(field, "") for field in GRADE_FIELDS}
    return grades


def _build_grading_sheet(
    results: List[Dict[str, str]],
    gold: Dict[str, Dict[str, str]],
    grades: Dict[Tuple[str, str], Dict[str, str]],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=GRADING_FIELDS)
        writer.writeheader()
        for result in results:
            question_id = str(result.get("id", "")).strip()
            mode = str(result.get("mode", "")).strip()
            gold_row = gold.get(question_id, {})
            existing = grades.get((question_id, mode), {})
            writer.writerow(
                {
                    "id": question_id,
                    "category": gold_row.get("category", ""),
                    "question": gold_row.get("question", ""),
                    "reference_answer": gold_row.get("reference_answer", ""),
                    "source_page": gold_row.get("source_page", ""),
                    "mode": mode,
                    "answer": result.get("answer", ""),
                    "sources": result.get("sources", ""),
                    "seconds": result.get("seconds", ""),
                    "refused": result.get("refused", ""),
                    "correct": existing.get("correct", ""),
                    "partly": existing.get("partly", ""),
                    "incorrect": existing.get("incorrect", ""),
                }
            )


def _section_overview(results: List[Dict[str, str]]) -> str:
    by_mode: DefaultDict[str, List[Dict[str, str]]] = defaultdict(list)
    for result in results:
        by_mode[str(result.get("mode", "")).strip()].append(result)

    rows = []
    for mode in ("rag", "baseline"):
        items = by_mode.get(mode, [])
        refused = sum(1 for item in items if str(item.get("refused", "")).lower() == "true")
        rate = (100.0 * refused / len(items)) if items else 0.0
        grounded = sum(
            1
            for item in items
            if str(item.get("refused", "")).lower() != "true" and (item.get("sources") or "").strip()
        )
        rows.append([mode, len(items), refused, "{:.1f}%".format(rate), grounded])

    return "## Run overview\n\n" + _markdown_table(
        ["Mode", "Answers", "Refusals", "Refusal rate", "Grounded answers with sources"],
        rows,
    )


def _section_times(results: List[Dict[str, str]]) -> str:
    by_mode: DefaultDict[str, List[float]] = defaultdict(list)
    for result in results:
        try:
            by_mode[str(result.get("mode", "")).strip()].append(float(result.get("seconds", "")))
        except (TypeError, ValueError):
            continue

    rows = []
    for mode in ("rag", "baseline"):
        values = by_mode.get(mode, [])
        rows.append(
            [
                mode,
                len(values),
                _fmt(statistics.mean(values) if values else None),
                _fmt(statistics.median(values) if values else None),
                _fmt(_p95(values)),
            ]
        )
    return "## Response time (seconds)\n\n" + _markdown_table(
        ["Mode", "N", "Mean", "Median", "p95"],
        rows,
    )


def _section_manual_grading(
    grading_rows: List[Dict[str, str]],
) -> Tuple[str, List[str]]:
    warnings: List[str] = []
    grouped: DefaultDict[Tuple[str, str], Dict[str, int]] = defaultdict(
        lambda: {"total": 0, "graded": 0, "correct": 0, "partly": 0, "incorrect": 0}
    )

    for row in grading_rows:
        category = (row.get("category") or "uncategorised").strip() or "uncategorised"
        mode = (row.get("mode") or "").strip()
        key = (category, mode)
        bucket = grouped[key]
        bucket["total"] += 1

        marked = [field for field in GRADE_FIELDS if _is_marked(row.get(field))]
        if len(marked) > 1:
            warnings.append(
                "id={} mode={} has more than one manual grade marked ({}).".format(
                    row.get("id", ""), mode, ", ".join(marked)
                )
            )
        if marked:
            bucket["graded"] += 1
            for field in marked:
                bucket[field] += 1

    rows = []
    total_graded = 0
    categories = sorted({key[0] for key in grouped})
    for category in categories:
        for mode in ("rag", "baseline"):
            if (category, mode) not in grouped:
                continue
            bucket = grouped[(category, mode)]
            total_graded += bucket["graded"]
            strict = (bucket["correct"] / bucket["graded"]) if bucket["graded"] else None
            rows.append(
                [
                    category,
                    mode,
                    bucket["total"],
                    bucket["graded"],
                    bucket["correct"],
                    bucket["partly"],
                    bucket["incorrect"],
                    "—" if strict is None else "{:.1f}%".format(100.0 * strict),
                ]
            )

    section = "## Accuracy by category (manual grades only)\n\n"
    if total_graded == 0:
        section += (
            "No manual grades entered yet. Fill the `correct`, `partly`, or `incorrect` "
            "columns in `eval/grading.csv` (use `1` or `x`), then re-run this script. "
            "Strict accuracy below means correct / graded; partial answers are reported "
            "separately, not weighted.\n\n"
        )
    section += _markdown_table(
        [
            "Category",
            "Mode",
            "Total",
            "Graded",
            "Correct",
            "Partly",
            "Incorrect",
            "Strict accuracy",
        ],
        rows,
    )
    return section, warnings


def _section_pairs(results: List[Dict[str, str]]) -> str:
    ids_by_mode: DefaultDict[str, set] = defaultdict(set)
    for result in results:
        ids_by_mode[str(result.get("mode", "")).strip()].add(str(result.get("id", "")).strip())
    paired = len(ids_by_mode.get("rag", set()) & ids_by_mode.get("baseline", set()))
    rag_only = len(ids_by_mode.get("rag", set()) - ids_by_mode.get("baseline", set()))
    baseline_only = len(ids_by_mode.get("baseline", set()) - ids_by_mode.get("rag", set()))
    return "\n## RAG vs baseline coverage\n\n" + _markdown_table(
        ["Paired question IDs", "RAG only", "Baseline only"],
        [[paired, rag_only, baseline_only]],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Summarise eval/results.csv into Markdown tables.")
    parser.add_argument("--results", default=str(config.EVAL_RESULTS_PATH))
    parser.add_argument("--gold", default=str(config.GOLD_PATH))
    parser.add_argument("--grading", default=str(config.EVAL_GRADING_PATH))
    parser.add_argument("--summary", default=str(config.EVAL_SUMMARY_PATH))
    args = parser.parse_args(argv)

    results_path = Path(args.results)
    if not results_path.exists():
        print("Results file not found: {}. Run eval/run_eval.py first.".format(results_path))
        return 1

    fields, results = _read_csv_with_fields(results_path)
    missing = RESULT_FIELDS - set(fields)
    if missing:
        print("Results file is missing columns: {}".format(", ".join(sorted(missing))))
        return 1

    gold = _load_gold(Path(args.gold))
    grading_path = Path(args.grading)
    grades = _load_existing_grades(grading_path)
    _build_grading_sheet(results, gold, grades, grading_path)

    _fields, grading_rows = _read_csv_with_fields(grading_path)
    warnings: List[str] = []

    generated = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    parts = [
        "# RAG advisor evaluation summary",
        "",
        "Generated: {}".format(generated),
        "",
        "Results: `{}`".format(results_path),
        "Manual grading sheet: `{}`".format(grading_path),
        "",
        _section_overview(results),
        "",
        _section_times(results),
        "",
        _section_pairs(results),
    ]
    grading_section, grading_warnings = _section_manual_grading(grading_rows)
    warnings.extend(grading_warnings)
    parts.extend(["", grading_section])

    if warnings:
        parts.extend(["", "## Grading warnings", ""])
        parts.extend(["- {}".format(warning) for warning in warnings])

    summary = "\n".join(parts).rstrip() + "\n"
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary, encoding="utf-8")

    print(summary)
    print("Wrote grading sheet: {}".format(grading_path))
    print("Wrote summary:       {}".format(summary_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
