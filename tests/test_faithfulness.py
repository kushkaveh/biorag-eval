"""Tests for HHEM faithfulness scoring.

Marked @pytest.mark.slow — requires downloading the HHEM model (~400MB).
Skipped automatically when running with: pytest -m "not slow"

These tests verify the model's calibration on clearly consistent and
clearly inconsistent (premise, hypothesis) pairs.
"""

import pytest


@pytest.mark.slow
class TestFaithfulnessScorer:
    """Tests for the FaithfulnessScorer class using the real HHEM model."""

    @pytest.fixture(autouse=True)
    def scorer(self):
        """Load FaithfulnessScorer, skipping gracefully if HHEM is unavailable."""
        try:
            from biorag_eval.evaluation.faithfulness import FaithfulnessScorer
            self._scorer = FaithfulnessScorer()
        except Exception as e:
            pytest.skip(f"HHEM model unavailable: {e}")

    def test_consistent_pair_scores_above_threshold(self):
        """A clearly supported statement should score > 0.5."""
        premise = "Aspirin reduces platelet aggregation and prevents myocardial infarction."
        hypothesis = "Yes"  # Supported by the premise
        score = self._scorer.score(premise, hypothesis)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        assert score > 0.5, f"Expected consistent pair to score > 0.5, got {score:.3f}"

    def test_inconsistent_pair_scores_below_threshold(self):
        """A statement that contradicts the premise should score < 0.5."""
        premise = "Aspirin is contraindicated in patients with peptic ulcer disease."
        hypothesis = "Aspirin is completely safe for all patients with stomach conditions."
        score = self._scorer.score(premise, hypothesis)
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0
        assert score < 0.5, f"Expected inconsistent pair to score < 0.5, got {score:.3f}"

    def test_score_returns_float_in_valid_range(self):
        """Score must always be in [0.0, 1.0]."""
        premise = "The study found no significant difference between groups."
        hypothesis = "No"
        score = self._scorer.score(premise, hypothesis)
        assert 0.0 <= score <= 1.0

    def test_score_batch_returns_correct_count(self):
        """score_batch should return one score per pair."""
        pairs = [
            ("Aspirin helps heart patients.", "Yes"),
            ("Vitamin C does not cure cancer.", "No"),
            ("Evidence is inconclusive.", "Maybe"),
        ]
        scores = self._scorer.score_batch(pairs)
        assert len(scores) == 3
        for s in scores:
            assert 0.0 <= s <= 1.0

    def test_score_batch_empty_returns_empty(self):
        """Empty batch should return empty list without error."""
        scores = self._scorer.score_batch([])
        assert scores == []

    def test_is_hallucinated_below_threshold(self):
        """is_hallucinated should return True when score < 0.5."""
        from biorag_eval.evaluation.faithfulness import FaithfulnessScorer
        assert FaithfulnessScorer.is_hallucinated(0.3) is True
        assert FaithfulnessScorer.is_hallucinated(0.49) is True

    def test_is_hallucinated_above_threshold(self):
        """is_hallucinated should return False when score >= 0.5."""
        from biorag_eval.evaluation.faithfulness import FaithfulnessScorer
        assert FaithfulnessScorer.is_hallucinated(0.5) is False
        assert FaithfulnessScorer.is_hallucinated(0.8) is False
