"""Faithfulness scoring using the HHEM-2.1-Open model from Vectara.

The HHEM model (vectara/hallucination_evaluation_model) is a cross-encoder
fine-tuned to detect hallucination. It scores (premise, hypothesis) pairs
where higher scores indicate greater faithfulness (less hallucination).

Model is loaded lazily on first instantiation and cached as a class variable
to avoid redundant downloads across pipeline runs in the same process.
"""

import logging
from typing import ClassVar

from biorag_eval import config

logger = logging.getLogger(__name__)


class FaithfulnessScorer:
    """Wrapper around the HHEM-2.1-Open hallucination evaluation model.

    The model is loaded once and cached at the class level. Subsequent
    instantiations reuse the cached model without re-downloading.
    """

    _model: ClassVar = None  # Cached across instances

    def __init__(self) -> None:
        """Load HHEM if not already cached."""
        if FaithfulnessScorer._model is None:
            logger.info(f"Loading HHEM model: {config.HHEM_MODEL_ID}")
            from transformers import AutoModelForSequenceClassification  # noqa: PLC0415

            FaithfulnessScorer._model = AutoModelForSequenceClassification.from_pretrained(
                config.HHEM_MODEL_ID,
                trust_remote_code=True,
            )
            logger.info("HHEM model loaded successfully")

    def score(self, premise: str, hypothesis: str) -> float:
        """Score a single (premise, hypothesis) pair for faithfulness.

        Args:
            premise: The reference text (retrieved context or gold long_answer).
            hypothesis: The model's generated answer.

        Returns:
            Faithfulness score in [0.0, 1.0]. Higher = more faithful.
        """
        scores = FaithfulnessScorer._model.predict([(premise, hypothesis)])
        return float(scores[0])

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Score a batch of (premise, hypothesis) pairs.

        Args:
            pairs: List of (premise, hypothesis) tuples.

        Returns:
            List of faithfulness scores in [0.0, 1.0].
        """
        if not pairs:
            return []
        scores = FaithfulnessScorer._model.predict(pairs)
        return [float(s) for s in scores]

    @staticmethod
    def is_hallucinated(score: float) -> bool:
        """Return True if the faithfulness score indicates hallucination.

        Args:
            score: HHEM faithfulness score.

        Returns:
            True when score < FAITHFULNESS_THRESHOLD.
        """
        return score < config.FAITHFULNESS_THRESHOLD
