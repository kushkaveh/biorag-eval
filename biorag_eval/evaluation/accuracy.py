"""Answer accuracy evaluation for BioRAG-Eval.

Parses model outputs into yes/no/maybe labels and computes classification
accuracy against PubMedQA gold labels.
"""

import logging
import re
from typing import Literal

from biorag_eval.data.schema import EvalResult

logger = logging.getLogger(__name__)

_VALID_ANSWERS: frozenset[str] = frozenset({"yes", "no", "maybe"})


def parse_answer(raw: str) -> Literal["yes", "no", "maybe"] | None:
    """Parse a model's raw output into a canonical yes/no/maybe label.

    Strips whitespace, lowercases, splits on the first word boundary
    (space, comma, or period), and maps to the valid label set.

    Args:
        raw: Raw model output string.

    Returns:
        Canonical label or None if the output cannot be parsed.
    """
    if not raw or not raw.strip():
        return None

    stripped = raw.strip().lower()
    # Split on whitespace, comma, or period to isolate the first token
    tokens = re.split(r"[\s,.]", stripped)
    first_token = tokens[0] if tokens else ""

    if first_token in _VALID_ANSWERS:
        return first_token  # type: ignore[return-value]

    return None


def compute_accuracy(predictions: list[EvalResult]) -> dict:
    """Compute classification accuracy metrics from a list of EvalResult objects.

    Excludes examples where parsed_answer is None from the accuracy denominator,
    but counts them in parse_failure_rate.

    Args:
        predictions: List of scored EvalResult objects.

    Returns:
        Dict with keys: overall_accuracy, per_class_accuracy (dict),
        parse_failure_rate, n_total, n_parsed.
    """
    n_total = len(predictions)
    if n_total == 0:
        return {
            "overall_accuracy": 0.0,
            "per_class_accuracy": {},
            "parse_failure_rate": 0.0,
            "n_total": 0,
            "n_parsed": 0,
        }

    parsed = [p for p in predictions if p.parsed_answer is not None]
    n_parsed = len(parsed)
    n_failed = n_total - n_parsed

    overall_accuracy = sum(1 for p in parsed if p.is_correct) / n_parsed if n_parsed > 0 else 0.0

    # Per-class accuracy
    classes = ["yes", "no", "maybe"]
    per_class: dict[str, float] = {}
    for cls in classes:
        cls_examples = [p for p in parsed if p.gold_answer == cls]
        if cls_examples:
            per_class[cls] = sum(1 for p in cls_examples if p.is_correct) / len(cls_examples)
        else:
            per_class[cls] = 0.0

    return {
        "overall_accuracy": overall_accuracy,
        "per_class_accuracy": per_class,
        "parse_failure_rate": n_failed / n_total,
        "n_total": n_total,
        "n_parsed": n_parsed,
    }
