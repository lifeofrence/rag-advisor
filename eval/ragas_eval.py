"""Optional RAGAS evaluation for grounded answers.

This script is intentionally optional and is not part of the pytest suite. It
re-retrieves contexts for each RAG result, then asks RAGAS to compute:

- faithfulness
- answer relevancy
- context precision
- context recall

Install extra packages first, for example:

    pip install "ragas>=0.2" datasets pandas

RAGAS needs its own evaluator LLM credentials (usually OPENAI_API_KEY). Those
credentials are separate from this project's chatbot provider settings.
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
from src.retriever import get_retriever


def _read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def _build_samples(
    results_path: Path,
    gold_path: Path,
    mode: str,
    top_k: int,
) -> List[Dict[str, Any]]:
    gold = {str(row.get("id", "")).strip(): row for row in _read_rows(gold_path)}
    results = [
        row
        for row in _read_rows(results_path)
        if str(row.get("mode", "")).strip() == mode
        and str(row.get("refused", "")).strip().lower() != "true"
    ]

    retriever = get_retriever()
    samples: List[Dict[str, Any]] = []
    for row in results:
        question_id = str(row.get("id", "")).strip()
        gold_row = gold.get(question_id, {})
        question = (gold_row.get("question") or "").strip()
        if not question:
            continue
        chunks = retriever.retrieve(question, top_k=top_k)
        samples.append(
            {
                "id": question_id,
                "user_input": question,
                "response": row.get("answer", ""),
                "retrieved_contexts": [chunk.text for chunk in chunks],
                "reference": gold_row.get("reference_answer", ""),
            }
        )
    return samples


def _run_modern(samples: List[Dict[str, Any]]) -> Any:
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    dataset = EvaluationDataset(
        samples=[
            SingleTurnSample(
                user_input=sample["user_input"],
                response=sample["response"],
                retrieved_contexts=sample["retrieved_contexts"],
                reference=sample["reference"],
            )
            for sample in samples
        ]
    )
    return evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
    )


def _run_legacy(samples: List[Dict[str, Any]]) -> Any:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    dataset = Dataset.from_dict(
        {
            "question": [sample["user_input"] for sample in samples],
            "answer": [sample["response"] for sample in samples],
            "contexts": [sample["retrieved_contexts"] for sample in samples],
            "ground_truth": [sample["reference"] for sample in samples],
        }
    )
    return evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run optional RAGAS metrics on RAG results.")
    parser.add_argument("--results", default=str(config.EVAL_RESULTS_PATH))
    parser.add_argument("--gold", default=str(config.GOLD_PATH))
    parser.add_argument("--out", default=str(config.PROJECT_ROOT / "eval" / "ragas_results.csv"))
    parser.add_argument("--mode", default="rag", choices=["rag"])
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    args = parser.parse_args(argv)

    results_path = Path(args.results)
    gold_path = Path(args.gold)
    if not results_path.exists():
        print("Results file not found: {}. Run eval/run_eval.py first.".format(results_path))
        return 1
    if not gold_path.exists():
        print("Gold file not found: {}".format(gold_path))
        return 1

    try:
        samples = _build_samples(results_path, gold_path, args.mode, args.top_k)
    except Exception as exc:
        print("Could not build RAGAS samples: {}: {}".format(type(exc).__name__, exc))
        return 1
    if not samples:
        print("No non-refused RAG results found.")
        return 1

    try:
        try:
            result = _run_modern(samples)
        except ImportError:
            result = _run_legacy(samples)
    except ImportError as exc:
        print(
            "RAGAS is not installed. Install it with: pip install 'ragas>=0.2' datasets pandas"
        )
        print("Import error: {}".format(exc))
        return 1
    except Exception as exc:
        print("RAGAS evaluation failed: {}: {}".format(type(exc).__name__, exc))
        print("Check the RAGAS evaluator LLM credentials/configuration.")
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = result.to_pandas()
    frame.to_csv(out_path, index=False)
    print(frame.describe().to_string())
    print("Wrote {}".format(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
