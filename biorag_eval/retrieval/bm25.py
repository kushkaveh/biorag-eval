"""BM25 retrieval over PubMedQA abstracts using rank-bm25.

Indexes the long_answer field (abstract conclusion) of training examples.
Returns RetrievedContext objects with top-k abstracts and their BM25 scores.
"""

import logging

from rank_bm25 import BM25Okapi

from biorag_eval import config
from biorag_eval.data.schema import Question, RetrievedContext

logger = logging.getLogger(__name__)


class BM25Retriever:
    """BM25Okapi retriever over a corpus of Question long_answer strings.

    Build the index from the training split; query it for each test question.
    """

    def __init__(self, corpus: list[Question]) -> None:
        """Build the BM25 index from the corpus.

        Args:
            corpus: Training-split questions. The long_answer field of each
                    is used as the document text.
        """
        self._corpus = corpus
        tokenized = [self._tokenize(q.long_answer) for q in corpus]
        self._index = BM25Okapi(tokenized)
        logger.info(f"Built BM25 index over {len(corpus)} documents")

    def retrieve(self, query: str, top_k: int = config.RETRIEVAL_TOP_K) -> RetrievedContext:
        """Retrieve the top-k most relevant abstracts for a query.

        Args:
            query: The question text.
            top_k: Number of documents to retrieve.

        Returns:
            RetrievedContext with the top-k abstract strings and BM25 scores.
        """
        tokenized_query = self._tokenize(query)
        scores = self._index.get_scores(tokenized_query)

        # Argsort descending — take top_k indices
        top_k = min(top_k, len(self._corpus))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        retrieved_abstracts = [self._corpus[i].long_answer for i in top_indices]
        bm25_scores = [float(scores[i]) for i in top_indices]

        return RetrievedContext(
            question_id="",  # Caller sets this after the fact if needed
            retrieved_abstracts=retrieved_abstracts,
            bm25_scores=bm25_scores,
        )

    def _tokenize(self, text: str) -> list[str]:
        """Lowercase and split on whitespace.

        Args:
            text: Input text to tokenize.

        Returns:
            List of lowercase tokens.
        """
        return text.lower().split()


if __name__ == "__main__":
    # Smoke test: build on 5 hardcoded sentences, verify top result is correct
    from biorag_eval.data.schema import Question

    corpus = [
        Question(
            id="1",
            question="Q1",
            context_sentences=[],
            long_answer="Aspirin reduces platelet aggregation and prevents heart attacks.",
            gold_answer="yes",
        ),
        Question(
            id="2",
            question="Q2",
            context_sentences=[],
            long_answer="Metformin lowers blood sugar in type 2 diabetes patients.",
            gold_answer="yes",
        ),
        Question(
            id="3",
            question="Q3",
            context_sentences=[],
            long_answer="Statins reduce LDL cholesterol and cardiovascular risk.",
            gold_answer="yes",
        ),
        Question(
            id="4",
            question="Q4",
            context_sentences=[],
            long_answer="Beta blockers slow heart rate and reduce blood pressure.",
            gold_answer="yes",
        ),
        Question(
            id="5",
            question="Q5",
            context_sentences=[],
            long_answer="ACE inhibitors prevent kidney damage in diabetic nephropathy.",
            gold_answer="yes",
        ),
    ]

    retriever = BM25Retriever(corpus)
    result = retriever.retrieve("Does aspirin prevent heart attacks?", top_k=1)
    print(f"Top result: {result.retrieved_abstracts[0]}")
    print(f"BM25 score: {result.bm25_scores[0]:.4f}")
    assert "aspirin" in result.retrieved_abstracts[0].lower(), "Expected aspirin document first"
    print("Smoke test passed.")
