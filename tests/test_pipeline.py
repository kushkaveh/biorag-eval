"""Tests for the EvaluationPipeline.

All model adapters and the FaithfulnessScorer are mocked — no API calls
or model downloads are made. The pipeline is run on 5 fixture examples.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from biorag_eval.data.loader import load_fixtures
from biorag_eval.data.schema import EvalResult
from biorag_eval.pipeline import EvaluationPipeline

FIXTURES_PATH = Path(__file__).parent / "fixtures" / "sample_pubmedqa.json"


@pytest.fixture
def mock_adapter(mocker):
    """Mock ModelAdapter that always returns ('Yes', 100.0)."""
    adapter = MagicMock()
    adapter.generate.return_value = ("Yes", 100.0)
    mocker.patch("biorag_eval.pipeline.get_adapter", return_value=adapter)
    return adapter


@pytest.fixture
def mock_scorer(mocker):
    """Mock FaithfulnessScorer that always returns 0.8."""
    scorer = MagicMock()
    scorer.score.return_value = 0.8
    mocker.patch("biorag_eval.pipeline.FaithfulnessScorer", return_value=scorer)
    return scorer


@pytest.fixture
def mock_load(mocker):
    """Mock load_pubmedqa to return fixture data split into train/test."""
    fixtures = load_fixtures(FIXTURES_PATH)
    train = fixtures[:5]
    test = fixtures[5:]
    mocker.patch("biorag_eval.pipeline.load_pubmedqa", return_value=(train, test))
    return train, test


@pytest.fixture
def mock_sleep(mocker):
    """Mock time.sleep to avoid delays during testing."""
    return mocker.patch("biorag_eval.pipeline.time.sleep")


class TestEvaluationPipelineRAG:
    """Tests for the pipeline in RAG condition."""

    def test_run_returns_list_of_eval_results(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep
    ):
        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="rag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        assert isinstance(results, list)
        assert len(results) == 5

    def test_all_results_are_eval_result_instances(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep
    ):
        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="rag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        for r in results:
            assert isinstance(r, EvalResult)

    def test_all_required_fields_populated(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep
    ):
        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="rag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        for r in results:
            assert r.question_id
            assert r.question
            assert r.gold_answer in {"yes", "no", "maybe"}
            assert r.condition == "rag"
            assert r.model == "claude-sonnet-4-6"
            assert isinstance(r.raw_output, str)
            assert isinstance(r.latency_ms, float)
            assert isinstance(r.is_correct, bool)
            assert 0.0 <= r.faithfulness_score <= 1.0
            assert isinstance(r.is_hallucinated, bool)

    def test_raw_output_matches_mock_return(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep
    ):
        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="rag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        for r in results:
            assert r.raw_output == "Yes"
            assert r.parsed_answer == "yes"

    def test_faithfulness_score_matches_mock_return(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep
    ):
        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="rag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        for r in results:
            assert r.faithfulness_score == 0.8
            assert r.is_hallucinated is False  # 0.8 >= 0.5

    def test_rag_condition_has_retrieved_contexts(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep
    ):
        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="rag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        for r in results:
            assert isinstance(r.retrieved_contexts, list)


class TestEvaluationPipelineNoRAG:
    """Tests for the pipeline in no-RAG condition."""

    def test_norag_condition_has_empty_retrieved_contexts(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep
    ):
        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="norag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        for r in results:
            assert r.condition == "norag"
            assert r.retrieved_contexts == []

    def test_norag_run_returns_5_results(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep
    ):
        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="norag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        assert len(results) == 5


class TestEvaluationPipelineErrorHandling:
    """Tests that the pipeline handles per-example errors gracefully."""

    def test_failed_example_is_skipped_not_crashed(
        self, mock_adapter, mock_scorer, mock_load, mock_sleep, mocker
    ):
        """Pipeline should skip failing examples rather than crash."""
        call_count = 0

        def _flaky_generate(question, context):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise RuntimeError("Simulated API failure")
            return ("Yes", 100.0)

        mock_adapter.generate.side_effect = _flaky_generate

        pipeline = EvaluationPipeline(
            model_id="claude-sonnet-4-6",
            dataset="pubmedqa",
            condition="rag",
            n=5,
            seed=42,
        )
        results = pipeline.run()
        # 4 should succeed, 1 should be skipped
        assert len(results) == 4
