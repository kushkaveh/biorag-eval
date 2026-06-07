"""Tests for BM25 retrieval."""

import pytest

from biorag_eval.data.schema import Question, RetrievedContext
from biorag_eval.retrieval.bm25 import BM25Retriever


def _make_question(id_: str, long_answer: str) -> Question:
    """Helper to create minimal Question objects for retrieval tests."""
    return Question(
        id=id_,
        question=f"Question {id_}",
        context_sentences=[],
        long_answer=long_answer,
        gold_answer="yes",
    )


CORPUS = [
    _make_question("1", "Aspirin reduces platelet aggregation and prevents heart attacks."),
    _make_question("2", "Metformin lowers blood glucose in type 2 diabetes patients."),
    _make_question("3", "Statins significantly reduce LDL cholesterol and cardiovascular events."),
    _make_question("4", "Beta blockers slow heart rate and reduce blood pressure effectively."),
    _make_question("5", "ACE inhibitors prevent kidney damage in diabetic nephropathy patients."),
]


@pytest.fixture
def retriever():
    """BM25Retriever built on the 5-sentence corpus."""
    return BM25Retriever(CORPUS)


class TestBM25Retriever:
    """Tests for the BM25Retriever class."""

    def test_retrieve_returns_top_k_results(self, retriever):
        result = retriever.retrieve("What reduces cholesterol?", top_k=3)
        assert isinstance(result, RetrievedContext)
        assert len(result.retrieved_abstracts) == 3
        assert len(result.bm25_scores) == 3

    def test_retrieve_returns_non_empty_strings(self, retriever):
        result = retriever.retrieve("heart disease treatment", top_k=2)
        for abstract in result.retrieved_abstracts:
            assert isinstance(abstract, str)
            assert len(abstract) > 0

    def test_scores_are_floats(self, retriever):
        result = retriever.retrieve("diabetes medication", top_k=2)
        for score in result.bm25_scores:
            assert isinstance(score, float)

    def test_top_k_equals_one(self, retriever):
        result = retriever.retrieve("aspirin heart attack", top_k=1)
        assert len(result.retrieved_abstracts) == 1
        assert len(result.bm25_scores) == 1

    def test_top_k_larger_than_corpus_is_clamped(self, retriever):
        result = retriever.retrieve("treatment", top_k=100)
        assert len(result.retrieved_abstracts) == len(CORPUS)

    def test_relevant_doc_scores_highest_for_aspirin_query(self, retriever):
        result = retriever.retrieve("aspirin platelet", top_k=1)
        assert "aspirin" in result.retrieved_abstracts[0].lower()

    def test_relevant_doc_scores_highest_for_metformin_query(self, retriever):
        result = retriever.retrieve("metformin diabetes glucose", top_k=1)
        assert "metformin" in result.retrieved_abstracts[0].lower()

    def test_scores_are_in_descending_order(self, retriever):
        result = retriever.retrieve("cardiovascular treatment", top_k=3)
        for i in range(len(result.bm25_scores) - 1):
            assert result.bm25_scores[i] >= result.bm25_scores[i + 1]

    def test_tokenize_lowercases(self, retriever):
        tokens = retriever._tokenize("Hello World")
        assert all(t == t.lower() for t in tokens)

    def test_tokenize_splits_on_whitespace(self, retriever):
        tokens = retriever._tokenize("one two three")
        assert tokens == ["one", "two", "three"]
