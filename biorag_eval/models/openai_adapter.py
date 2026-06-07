"""OpenAI GPT adapter for BioRAG-Eval.

Uses the official openai SDK. Reads OPENAI_API_KEY from the environment.
"""

import logging
import os

import openai

from biorag_eval import config
from biorag_eval.models.base import SYSTEM_PROMPT, ModelAdapter

logger = logging.getLogger(__name__)


class OpenAIAdapter(ModelAdapter):
    """ModelAdapter implementation for OpenAI GPT models."""

    def __init__(self, model_id: str) -> None:
        """Initialise the OpenAI client.

        Args:
            model_id: OpenAI model string (e.g. 'gpt-4o-mini').
        """
        super().__init__(model_id)
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise OSError("OPENAI_API_KEY environment variable is not set.")
        self._client = openai.OpenAI(api_key=api_key)

    def generate(self, question: str, context: str) -> tuple[str, float]:
        """Call the OpenAI Chat API and return the response text and latency.

        Args:
            question: The biomedical question.
            context: Retrieved context (empty string for no-RAG).

        Returns:
            Tuple of (raw_output, latency_ms).
        """
        user_content = self.build_prompt(question, context)

        timer = self._measure()
        with timer:
            response = self._client.chat.completions.create(
                model=self.model_id,
                max_tokens=config.MAX_TOKENS,
                temperature=config.TEMPERATURE,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
            )

        raw_output = response.choices[0].message.content.strip()
        logger.debug(f"OpenAI [{self.model_id}] -> '{raw_output}' ({timer.ms:.0f}ms)")
        return raw_output, timer.ms
