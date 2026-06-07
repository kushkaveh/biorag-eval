"""Abstract base class for all model adapters in BioRAG-Eval.

The prompt template is implemented once here so it is identical across
all models. Subclasses only need to implement generate().
"""

import time
from abc import ABC, abstractmethod

SYSTEM_PROMPT = (
    "You are a precise biomedical question answering system. "
    "Answer the question based strictly on the provided context. "
    "If the context is empty, answer based on your training knowledge. "
    "Respond with ONLY one of: Yes, No, or Maybe. "
    "Do not explain your answer."
)


class ModelAdapter(ABC):
    """Unified interface for all model backends.

    All generation parameters (temperature, max_tokens) are sourced from
    biorag_eval.config. Subclasses must not override them.
    """

    def __init__(self, model_id: str) -> None:
        """Initialise the adapter with the model's API string.

        Args:
            model_id: The model string used in API calls (e.g. 'claude-sonnet-4-6').
        """
        self.model_id = model_id

    @abstractmethod
    def generate(self, question: str, context: str) -> tuple[str, float]:
        """Generate a yes/no/maybe answer for the given question and context.

        Args:
            question: The biomedical question text.
            context: Retrieved context string (empty string for no-RAG condition).

        Returns:
            Tuple of (raw_output, latency_ms) where raw_output is the model's
            raw text response and latency_ms is the wall-clock generation time.
        """
        ...

    def build_prompt(self, question: str, context: str) -> str:
        """Build the standard user-turn prompt.

        This method is identical for all adapters. The system prompt is
        handled separately in each adapter's API call. This returns only
        the user-turn content.

        Args:
            question: The biomedical question text.
            context: Retrieved context string (may be empty for no-RAG).

        Returns:
            Formatted user message string.
        """
        return (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer (Yes, No, or Maybe):"
        )

    def _measure(self) -> "_Timer":
        """Return a context manager that measures elapsed wall-clock time."""
        return _Timer()


class _Timer:
    """Simple context manager that measures wall-clock elapsed time in ms."""

    def __enter__(self) -> "_Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000

    @property
    def ms(self) -> float:
        """Elapsed time in milliseconds."""
        return self.elapsed_ms
