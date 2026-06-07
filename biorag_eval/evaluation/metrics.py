"""Aggregate metric computation for BioRAG-Eval.

Computes RunSummary objects from lists of EvalResult, and retrieval impact
deltas comparing RAG vs no-RAG conditions.
"""

import logging

from biorag_eval.data.schema import EvalResult, RunSummary
from biorag_eval.evaluation.accuracy import compute_accuracy

logger = logging.getLogger(__name__)


def compute_run_summary(
    results: list[EvalResult],
    model: str,
    dataset: str,
    condition: str,
) -> RunSummary:
    """Compute aggregated metrics for a completed evaluation run.

    Args:
        results: List of EvalResult objects from a single run.
        model: Model ID string.
        dataset: Dataset name string.
        condition: 'rag' or 'norag'.

    Returns:
        RunSummary with all aggregate metrics populated.
    """
    accuracy_stats = compute_accuracy(results)

    faithfulness_scores = [r.faithfulness_score for r in results]
    mean_faithfulness = (
        sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0.0
    )
    hallucination_rate = (
        sum(1 for r in results if r.is_hallucinated) / len(results) if results else 0.0
    )

    return RunSummary(
        model=model,
        dataset=dataset,
        condition=condition,  # type: ignore[arg-type]
        n_total=accuracy_stats["n_total"],
        n_parsed=accuracy_stats["n_parsed"],
        accuracy=accuracy_stats["overall_accuracy"],
        mean_faithfulness=mean_faithfulness,
        hallucination_rate=hallucination_rate,
        parse_failure_rate=accuracy_stats["parse_failure_rate"],
        per_class_accuracy=accuracy_stats["per_class_accuracy"],
    )


def compute_retrieval_delta(rag_summary: RunSummary, norag_summary: RunSummary) -> dict:
    """Compute retrieval impact: how much RAG improves or hurts metrics.

    A positive delta means retrieval helped. A negative delta means
    retrieval hurt — a genuine finding worth reporting.

    Args:
        rag_summary: Metrics from the RAG condition.
        norag_summary: Metrics from the no-RAG condition.

    Returns:
        Dict with accuracy_delta, faithfulness_delta, hallucination_rate_delta.
    """
    return {
        "model": rag_summary.model,
        "dataset": rag_summary.dataset,
        "accuracy_delta": rag_summary.accuracy - norag_summary.accuracy,
        "faithfulness_delta": rag_summary.mean_faithfulness - norag_summary.mean_faithfulness,
        "hallucination_rate_delta": (
            rag_summary.hallucination_rate - norag_summary.hallucination_rate
        ),
    }
