"""Hugging Face Inference API adapter for BioRAG-Eval.

Uses huggingface_hub.InferenceClient. Reads HF_TOKEN from the environment.
Note: HF Inference API does not support temperature=0.0 — uses 0.01 + do_sample=False.
"""

import logging
import os

from huggingface_hub import InferenceClient

from biorag_eval import config
from biorag_eval.models.base import SYSTEM_PROMPT, ModelAdapter

logger = logging.getLogger(__name__)

# Temperature 0.0 is rejected by the HF Inference API; use 0.01 as the minimum.
_HF_TEMPERATURE: float = 0.01


class HuggingFaceAdapter(ModelAdapter):
    """ModelAdapter implementation for Hugging Face Inference API models."""

    def __init__(self, model_id: str) -> None:
        """Initialise the HF Inference client.

        Args:
            model_id: HF model string (e.g. 'BioMistral/BioMistral-7B').
        """
        super().__init__(model_id)
        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            raise OSError("HF_TOKEN environment variable is not set.")
        self._client = InferenceClient(model=model_id, token=hf_token)

    def generate(self, question: str, context: str) -> tuple[str, float]:
        """Call the HF Inference API and return the response text and latency.

        Uses the chat_completion endpoint when available (instruct models),
        falling back to text_generation with an explicit prompt for base models.

        Args:
            question: The biomedical question.
            context: Retrieved context (empty string for no-RAG).

        Returns:
            Tuple of (raw_output, latency_ms).
        """
        user_content = self.build_prompt(question, context)

        timer = self._measure()
        with timer:
            try:
                # Prefer chat_completion (works for instruct models)
                response = self._client.chat_completion(
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    max_tokens=config.MAX_TOKENS,
                    temperature=_HF_TEMPERATURE,
                )
                raw_output = response.choices[0].message.content.strip()
            except Exception:
                # Fall back to text_generation for base models
                full_prompt = f"{SYSTEM_PROMPT}\n\n{user_content}"
                response = self._client.text_generation(
                    full_prompt,
                    max_new_tokens=config.MAX_TOKENS,
                    temperature=_HF_TEMPERATURE,
                    do_sample=False,
                )
                raw_output = response.strip()

        logger.debug(f"HuggingFace [{self.model_id}] -> '{raw_output}' ({timer.ms:.0f}ms)")
        return raw_output, timer.ms
