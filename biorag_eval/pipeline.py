"""Main evaluation pipeline for BioRAG-Eval.

Orchestrates data loading, BM25 retrieval, model generation,
faithfulness scoring, and result assembly into EvalResult objects.

Nothing is loaded at __init__ time — all expensive initialisation happens
inside run() so the pipeline can be instantiated cheaply in tests.
"""

import logging
import random
import time
from typing import Literal

from tqdm import tqdm

from biorag_eval import config
from biorag_eval.data.loader import load_fixtures, load_pubmedqa
from biorag_eval.data.schema import EvalResult, Question
from biorag_eval.evaluation.accuracy import parse_answer
from biorag_eval.evaluation.faithfulness import FaithfulnessScorer
from biorag_eval.models import get_adapter
from biorag_eval.retrieval.bm25 import BM25Retriever

logger = logging.getLogger(__name__)


class EvaluationPipeline:
    """End-to-end evaluation pipeline for a single model × condition run.

    Usage::

        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="rag",
            n=500,
            seed=42,
        )
        results = pipeline.run()
    """

    def __init__(
        self,
        model_id: str,
        dataset: str,
        condition: Literal["rag", "norag"],
        n: int = config.DEFAULT_N_EXAMPLES,
        seed: int = config.EVAL_SEED,
        use_fixtures: bool = False,
    ) -> None:
        """Configure the pipeline without loading any data or models.

        Args:
            model_id: One of the keys in config.MODELS.
            dataset: Dataset name (e.g. 'pubmedqa').
            condition: 'rag' or 'norag'.
            n: Number of test examples to evaluate.
            seed: Random seed for reproducible example ordering.
            use_fixtures: If True, use offline fixtures instead of loading from HF.
        """
        self.model_id = model_id
        self.dataset = dataset
        self.condition = condition
        self.n = n
        self.seed = seed
        self.use_fixtures = use_fixtures

    def run(self) -> list[EvalResult]:
        """Execute the full evaluation pipeline and return scored results.

        Steps:
        1. Load dataset (train + test splits)
        2. Build BM25 index on training split
        3. Load model adapter
        4. Load faithfulness scorer
        5. For each test question: retrieve → generate → parse → score → record
        6. Return list of EvalResult

        Returns:
            List of EvalResult, one per evaluated example.
        """
        # ------------------------------------------------------------------
        # 1. Load data
        # ------------------------------------------------------------------
        if self.use_fixtures:
            fixtures = load_fixtures()
            train_set = fixtures[:5]
            test_set = fixtures[5:]
            logger.info(f"Using fixtures: {len(train_set)} train, {len(test_set)} test")
        else:
            train_set, test_set = load_pubmedqa()

        # Deterministic ordering of test set
        rng = random.Random(self.seed)
        test_sample: list[Question] = list(test_set)
        rng.shuffle(test_sample)
        test_sample = test_sample[: self.n]
        logger.info(
            f"Evaluating {len(test_sample)} examples "
            f"[model={self.model_id}, condition={self.condition}]"
        )

        # ------------------------------------------------------------------
        # 2. Build BM25 index
        # ------------------------------------------------------------------
        retriever = BM25Retriever(train_set)

        # ------------------------------------------------------------------
        # 3. Load model adapter
        # ------------------------------------------------------------------
        adapter = get_adapter(self.model_id)

        # ------------------------------------------------------------------
        # 4. Load faithfulness scorer
        # ------------------------------------------------------------------
        scorer = FaithfulnessScorer()

        # ------------------------------------------------------------------
        # 5. Per-example evaluation loop
        # ------------------------------------------------------------------
        results: list[EvalResult] = []

        for question in tqdm(test_sample, desc=f"{self.model_id} [{self.condition}]"):
            try:
                result = self._evaluate_one(question, retriever, adapter, scorer)
                results.append(result)
            except Exception as exc:
                logger.error(
                    f"Failed on question {question.id}: {exc!r}. Skipping."
                )
                continue

            # Rate limiting — applied after API call
            time.sleep(config.RATE_LIMIT_SLEEP)

        logger.info(
            f"Completed {len(results)}/{len(test_sample)} examples for "
            f"{self.model_id} [{self.condition}]"
        )
        return results

    def _evaluate_one(
        self,
        question: Question,
        retriever: BM25Retriever,
        adapter,
        scorer: FaithfulnessScorer,
    ) -> EvalResult:
        """Evaluate a single question and return a scored EvalResult.

        Args:
            question: The Question to evaluate.
            retriever: Configured BM25Retriever.
            adapter: Instantiated ModelAdapter.
            scorer: Instantiated FaithfulnessScorer.

        Returns:
            EvalResult with all fields populated.
        """
        # Retrieve context (RAG) or use empty string (no-RAG)
        if self.condition == "rag":
            retrieved = retriever.retrieve(question.question)
            retrieved.question_id = question.id
            retrieved_abstracts = retrieved.retrieved_abstracts
            context = self._assemble_context(retrieved_abstracts)
        else:
            retrieved_abstracts = []
            context = ""

        # Generate answer
        raw_output, latency_ms = adapter.generate(question.question, context)

        # Parse answer
        parsed = parse_answer(raw_output)

        # Faithfulness scoring
        # For RAG: premise = assembled context
        # For no-RAG: premise = gold long_answer (the abstract conclusion)
        faithfulness_premise = context if self.condition == "rag" else question.long_answer
        faithfulness_score = scorer.score(faithfulness_premise, raw_output)

        is_correct = parsed == question.gold_answer if parsed is not None else False

        return EvalResult(
            question_id=question.id,
            question=question.question,
            gold_answer=question.gold_answer,
            retrieved_contexts=retrieved_abstracts,
            condition=self.condition,
            model=self.model_id,
            raw_output=raw_output,
            parsed_answer=parsed,
            latency_ms=latency_ms,
            is_correct=is_correct,
            faithfulness_score=faithfulness_score,
            is_hallucinated=faithfulness_score < config.FAITHFULNESS_THRESHOLD,
        )

    def _assemble_context(self, abstracts: list[str]) -> str:
        """Join retrieved abstracts and truncate to MAX_CONTEXT_TOKENS words.

        Args:
            abstracts: List of abstract strings to concatenate.

        Returns:
            Assembled context string, word-truncated to MAX_CONTEXT_TOKENS.
        """
        joined = config.CONTEXT_SEPARATOR.join(abstracts)
        words = joined.split()
        if len(words) > config.MAX_CONTEXT_TOKENS:
            joined = " ".join(words[: config.MAX_CONTEXT_TOKENS])
        return joined
