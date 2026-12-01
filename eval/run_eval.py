"""Run gold questions through RAG and baseline modes.

Output columns are exactly: id, mode, answer, sources, seconds, refused.
Manual accuracy grading happens later in ``eval/summarize.py``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.rag import answer

RESULT_FIELDS = ["id", "mode", "answer", "sources", "seconds", "refused"]
REQUIRED_GOLD_FIELDS = {"id", "category", "question", "reference_answer", "source_page"}


def _format_sources(sources: List[Dict[str, Any]]) -> str:
    return "; ".join(
        "{} p.{}".format(source.get("source", ""), source.get("page", ""))
        for source in sources
    )


def _read_gold(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError("Gold file not found: {}".format(path))
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_GOLD_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                "Gold file is missing required columns: {}".format(", ".join(sorted(missing)))
            )
        return [dict(row) for row in reader if (row.get("question") or "").strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG and baseline answers on gold.csv.")
    parser.add_argument("--gold", default=str(config.GOLD_PATH), help="path to gold CSV")
    parser.add_argument("--out", default=str(config.EVAL_RESULTS_PATH), help="path to results CSV")
    parser.add_argument(
        "--modes",
        default="rag,baseline",
        help="comma-separated modes to run (default: rag,baseline)",
    )
    parser.add_argument("--limit", type=int, default=None, help="only run the first N questions")
    args = parser.parse_args(argv)

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    invalid = [mode for mode in modes if mode not in {"rag", "baseline"}]
    if invalid:
        print("Invalid mode(s): {}".format(", ".join(invalid)), file=sys.stderr)
        return 2
    if not modes:
        print("At least one mode is required.", file=sys.stderr)
        return 2

    try:
        rows = _read_gold(Path(args.gold))
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    if args.limit is not None:
        rows = rows[: max(0, args.limit)]
    if not rows:
        print(
            "No gold questions found. Add rows to {} first.".format(args.gold),
            file=sys.stderr,
        )
        return 1

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)

    print("Evaluating {} question(s) in mode(s): {}".format(len(rows), ", ".join(modes)))
    failures = 0
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()

        for number, row in enumerate(rows, start=1):
            question_id = str(row.get("id", "")).strip() or str(number)
            question = (row.get("question") or "").strip()
            for mode in modes:
                try:
                    result = answer(question, mode=mode, log=False)
                except Exception as exc:
                    failures += 1
                    print(
                        "  [{}] {} failed: {}: {}".format(
                            question_id, mode, type(exc).__name__, exc
                        ),
                        file=sys.stderr,
                    )
                    continue

                writer.writerow(
                    {
                        "id": question_id,
                        "mode": mode,
                        "answer": result["answer"],
                        "sources": _format_sources(result["sources"]),
                        "seconds": "{:.4f}".format(float(result["seconds"])),
                        "refused": "true" if result["refused"] else "false",
                    }
                )
                handle.flush()
            print("  [{}/{}] {}".format(number, len(rows), question_id))

    print("Wrote {}".format(output))
    if failures:
        print("{} request(s) failed and were not written.".format(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
