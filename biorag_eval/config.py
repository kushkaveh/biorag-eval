"""Central configuration for BioRAG-Eval.

All constants, dataset identifiers, model strings, and path definitions
live here. This is the single source of truth — never duplicate these values
in other modules.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

DATASETS: dict[str, dict] = {
    "pubmedqa": {
        "hf_id": "qiaojin/PubMedQA",
        "hf_config": "pqa_labeled",
        "task": "yes_no_maybe",
    },
    "medqa": {
        "hf_id": "bigbio/med_qa",
        "hf_config": "med_qa_en_source",
        "task": "multiple_choice",
    },
}

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

MODELS: dict[str, dict] = {
    "claude-sonnet-4-6": {
        "model_string": "claude-sonnet-4-6",
        "adapter": "anthropic",
        "api_key_env": "ANTHROPIC_API_KEY",
    },
    "gpt-4o-mini": {
        "model_string": "gpt-4o-mini",
        "adapter": "openai",
        "api_key_env": "OPENAI_API_KEY",
    },
    "biomistral-7b": {
        "model_string": "BioMistral/BioMistral-7B",
        "adapter": "hf",
        "api_key_env": "HF_TOKEN",
    },
    "llama-3.1-8b": {
        "model_string": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "adapter": "hf",
        "api_key_env": "HF_TOKEN",
    },
}

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

RETRIEVAL_TOP_K: int = 3
CONTEXT_SEPARATOR: str = "\n\n---\n\n"
MAX_CONTEXT_TOKENS: int = 2000  # Approximated as word count

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

EVAL_SEED: int = 42
DEFAULT_N_EXAMPLES: int = 500
FAITHFULNESS_THRESHOLD: float = 0.5  # Below this = hallucinated

# ---------------------------------------------------------------------------
# Generation parameters
# ---------------------------------------------------------------------------

TEMPERATURE: float = 0.0
MAX_TOKENS: int = 10
RATE_LIMIT_SLEEP: float = 0.5  # Seconds between API calls

# ---------------------------------------------------------------------------
# Faithfulness model
# ---------------------------------------------------------------------------

HHEM_MODEL_ID: str = "vectara/hallucination_evaluation_model"

# ---------------------------------------------------------------------------
# Paths — all relative to repo root (where scripts are run from)
# ---------------------------------------------------------------------------

RESULTS_DIR: Path = Path("results")
FIXTURES_DIR: Path = Path("tests") / "fixtures"
DOCS_DIR: Path = Path("docs")
FIGURES_DIR: Path = DOCS_DIR / "figures"
