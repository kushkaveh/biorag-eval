"""Tests for data loading and answer parsing utilities."""

from pathlib import Path

import pytest

from biorag_eval.data.loader import load_fixtures
from biorag_eval.data.schema import Question
from biorag_eval.evaluation.accuracy import parse_answer

FIXTURES_PATH = Path(__file__).parent / "fixtures" / "sample_pubmedqa.json"


class TestLoadFixtures:
    """Tests for the load_fixtures() function."""

    def test_returns_exactly_10_items(self):
        questions = load_fixtures(FIXTURES_PATH)
        assert len(questions) == 10

    def test_all_items_are_question_instances(self):
        questions = load_fixtures(FIXTURES_PATH)
        for q in questions:
            assert isinstance(q, Question)

    def test_all_required_fields_present(self):
        questions = load_fixtures(FIXTURES_PATH)
        for q in questions:
            assert isinstance(q.id, str) and q.id
            assert isinstance(q.question, str) and q.question
            assert isinstance(q.context_sentences, list)
            assert len(q.context_sentences) > 0
            assert isinstance(q.long_answer, str) and q.long_answer
            assert q.gold_answer in {"yes", "no", "maybe"}

    def test_gold_answers_are_valid(self):
        questions = load_fixtures(FIXTURES_PATH)
        valid = {"yes", "no", "maybe"}
        for q in questions:
            assert q.gold_answer in valid

    def test_fixture_has_all_three_classes(self):
        questions = load_fixtures(FIXTURES_PATH)
        answers = {q.gold_answer for q in questions}
        assert "yes" in answers
        assert "no" in answers
        assert "maybe" in answers


class TestParseAnswer:
    """Tests for the parse_answer() function."""

    @pytest.mark.parametrize("raw,expected", [
        ("Yes", "yes"),
        ("yes", "yes"),
        ("YES", "yes"),
        ("No", "no"),
        ("no", "no"),
        ("NO", "no"),
        ("Maybe", "maybe"),
        ("maybe", "maybe"),
        ("MAYBE", "maybe"),
        ("Yes\n", "yes"),
        ("Yes, because...", "yes"),
        ("No. The evidence...", "no"),
        ("maybe not", "maybe"),
    ])
    def test_valid_answers_parsed_correctly(self, raw, expected):
        assert parse_answer(raw) == expected

    @pytest.mark.parametrize("raw", [
        "I don't know",
        "42",
        "The answer is yes",
        "Uncertain",
        "",
        "   ",
        "None of the above",
    ])
    def test_invalid_answers_return_none(self, raw):
        assert parse_answer(raw) is None
