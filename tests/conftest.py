"""Pytest configuration and shared fixtures for BioRAG-Eval tests."""

import json
from pathlib import Path

import pytest


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "slow: marks tests as slow — requires HHEM model download (deselect with '-m not slow')",
    )


@pytest.fixture
def fixtures_dir() -> Path:
    """Return the path to the test fixtures directory."""
    return Path(__file__).parent / "fixtures"


@pytest.fixture
def sample_questions(fixtures_dir):
    """Load the 10-example PubMedQA fixture as raw dicts."""
    with open(fixtures_dir / "sample_pubmedqa.json", encoding="utf-8") as f:
        return json.load(f)
