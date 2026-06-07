"""Pydantic v2 data models for BioRAG-Eval.

All structured data in the pipeline flows through these models.
Use model.model_dump() (not .dict()) for serialisation.
"""

from typing import Literal

from pydantic import BaseModel, Field


class Question(BaseModel):
    """A single biomedical question with associated context and gold label."""

    id: str = Field(description="Unique question identifier (pubid from PubMedQA)")
    question: str = Field(description="The question text")
    context_sentences: list[str] = Field(
        description="List of context sentences from the source abstract"
    )
    long_answer: str = Field(
        description="The abstract conclusion / long-form gold answer"
    )
    gold_answer: Literal["yes", "no", "maybe"] = Field(
        description="Gold label for yes/no/maybe classification"
    )


class RetrievedContext(BaseModel):
    """BM25 retrieval result for a single question."""

    question_id: str = Field(description="ID of the query question")
    retrieved_abstracts: list[str] = Field(
        description="Top-k retrieved abstract strings (long_answer fields)"
    )
    bm25_scores: list[float] = Field(
        description="Raw BM25 scores corresponding to retrieved_abstracts"
    )


class Prediction(BaseModel):
    """Raw model output for a single question under a given condition."""

    question_id: str
    question: str
    gold_answer: Literal["yes", "no", "maybe"]
    retrieved_contexts: list[str] = Field(
        default_factory=list,
        description="Retrieved abstract strings used as context (empty for no-RAG)",
    )
    condition: Literal["rag", "norag"]
    model: str
    raw_output: str
    parsed_answer: Literal["yes", "no", "maybe"] | None = None
    latency_ms: float


class EvalResult(Prediction):
    """Prediction enriched with evaluation scores."""

    is_correct: bool
    faithfulness_score: float = Field(
        description="HHEM score 0.0-1.0; higher = more faithful"
    )
    is_hallucinated: bool = Field(
        description="True when faithfulness_score < FAITHFULNESS_THRESHOLD"
    )


class RunSummary(BaseModel):
    """Aggregated metrics for a single model × dataset × condition run."""

    model: str
    dataset: str
    condition: Literal["rag", "norag"]
    n_total: int = Field(description="Total examples attempted")
    n_parsed: int = Field(description="Examples where answer was successfully parsed")
    accuracy: float = Field(description="Fraction correct among parsed examples")
    mean_faithfulness: float = Field(description="Mean HHEM faithfulness score")
    hallucination_rate: float = Field(
        description="Fraction of examples with faithfulness_score < threshold"
    )
    parse_failure_rate: float = Field(
        description="Fraction of examples where answer could not be parsed"
    )
    per_class_accuracy: dict[str, float] = Field(
        default_factory=dict,
        description="Accuracy broken down by gold label class",
    )
