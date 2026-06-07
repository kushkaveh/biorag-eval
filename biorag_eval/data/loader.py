"""Dataset loading utilities for BioRAG-Eval.

Handles PubMedQA (primary) and fixture data for offline testing.

Test split strategy: Sort all 1000 pqa_labeled examples by their pubid string,
then take the last 500 as the test set and the first 500 as the training set.
This is fully deterministic without requiring a hardcoded ID list.
"""

import json
import logging
from pathlib import Path

from biorag_eval import config
from biorag_eval.data.schema import Question

logger = logging.getLogger(__name__)


def _map_pubmedqa_example(example: dict) -> Question:
    """Map a raw PubMedQA HuggingFace example to a Question schema object.

    The PubMedQA dataset has a nested context field:
      example["context"]["contexts"] -> list of sentences
    """
    context_sentences: list[str] = example["context"]["contexts"]
    return Question(
        id=str(example["pubid"]),
        question=example["question"],
        context_sentences=context_sentences,
        long_answer=example["long_answer"],
        gold_answer=example["final_decision"].lower(),
    )


def load_pubmedqa(split: str = "train") -> tuple[list[Question], list[Question]]:
    """Load PubMedQA pqa_labeled and return (train_set, test_set).

    Both sets are derived from the single 'train' split of pqa_labeled by
    sorting on pubid and partitioning: train = first 500, test = last 500.

    Args:
        split: Ignored — kept for API compatibility. Always loads full dataset.

    Returns:
        Tuple of (train_questions, test_questions), each a list of Question.
    """
    from datasets import load_dataset  # noqa: PLC0415 — deferred to avoid import-time network

    logger.info("Loading PubMedQA pqa_labeled from Hugging Face Hub...")
    ds = load_dataset(
        config.DATASETS["pubmedqa"]["hf_id"],
        config.DATASETS["pubmedqa"]["hf_config"],
    )
    raw_examples = ds["train"]
    logger.info(f"Loaded {len(raw_examples)} total examples from pqa_labeled")

    all_questions = [_map_pubmedqa_example(ex) for ex in raw_examples]

    # Deterministic split: sort by pubid string, last 500 = test
    sorted_questions = sorted(all_questions, key=lambda q: q.id)
    train_set = sorted_questions[:500]
    test_set = sorted_questions[500:]

    logger.info(f"Split: {len(train_set)} train, {len(test_set)} test")
    return train_set, test_set


def get_test_ids() -> set[str]:
    """Return the set of 500 test question IDs used in evaluation.

    Loads the full dataset to compute the deterministic split. The test set
    is the last 500 examples when all 1000 are sorted by pubid string.
    """
    _, test_set = load_pubmedqa()
    return {q.id for q in test_set}


def load_fixtures(path: Path | None = None) -> list[Question]:
    """Load the offline test fixtures from sample_pubmedqa.json.

    Args:
        path: Optional explicit path. Defaults to config.FIXTURES_DIR / sample_pubmedqa.json.

    Returns:
        List of 10 Question objects for use in unit tests.
    """
    if path is None:
        path = config.FIXTURES_DIR / "sample_pubmedqa.json"

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    questions = [Question(**item) for item in raw]
    logger.debug(f"Loaded {len(questions)} fixture examples from {path}")
    return questions


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    train, test = load_pubmedqa()
    print(f"Train set size: {len(train)}")
    print(f"Test set size:  {len(test)}")
    print(f"First train example ID: {train[0].id}")
    print(f"First test example ID:  {test[0].id}")
