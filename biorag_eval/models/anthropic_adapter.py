"""Anthropic Claude adapter for BioRAG-Eval.

Uses the official anthropic SDK. Reads ANTHROPIC_API_KEY from the environment.
Implements one automatic retry on API errors with a 2-second delay.
"""

import logging
import os
import time

import anthropic

from biorag_eval import config
from biorag_eval.models.base import SYSTEM_PROMPT, ModelAdapter

logger = logging.getLogger(__name__)


class AnthropicAdapter(ModelAdapter):
    """ModelAdapter implementation for Anthropic Claude models."""

    def __init__(self, model_id: str) -> None:
        """Initialise the Anthropic client.

        Args:
            model_id: Claude model string (e.g. 'claude-sonnet-4-6').
        """
        super().__init__(model_id)
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise OSError("ANTHROPIC_API_KEY environment variable is not set.")
        self._client = anthropic.Anthropic(api_key=api_key)

    def generate(self, question: str, context: str) -> tuple[str, float]:
        """Call the Claude API and return the response text and latency.

        Retries once on API errors with a 2-second wait.

        Args:
            question: The biomedical question.
            context: Retrieved context (empty string for no-RAG).

        Returns:
            Tuple of (raw_output, latency_ms).
        """
        user_content = self.build_prompt(question, context)

        for attempt in range(2):
            try:
                timer = self._measure()
                with timer:
                    response = self._client.messages.create(
                        model=self.model_id,
                        max_tokens=config.MAX_TOKENS,
                        temperature=config.TEMPERATURE,
                        system=SYSTEM_PROMPT,
                        messages=[{"role": "user", "content": user_content}],
                    )
                raw_output = response.content[0].text.strip()
                logger.debug(
                    f"Anthropic [{self.model_id}] -> '{raw_output}' ({timer.ms:.0f}ms)"
                )
                return raw_output, timer.ms

            except anthropic.APIError as e:
                if attempt == 0:
                    logger.warning(f"Anthropic API error (attempt 1): {e}. Retrying in 2s...")
                    time.sleep(2)
                else:
                    logger.error(f"Anthropic API error (attempt 2): {e}. Giving up.")
                    raise

        raise RuntimeError("Unreachable")
