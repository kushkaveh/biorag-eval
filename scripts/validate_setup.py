"""Pre-flight validation script for BioRAG-Eval.

Checks that all API keys are present and functional, that the dataset
loads correctly, and that core dependencies work. Prints [PASS] / [FAIL]
for each check and exits 0 if all pass, 1 if any fail.

Usage:
    python scripts/validate_setup.py
"""

import os
import sys
from pathlib import Path

# Ensure the repo root is on the path when run as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()


def _check(label: str, ok: bool, message: str = "") -> bool:
    status = "[PASS]" if ok else "[FAIL]"
    suffix = f" -- {message}" if message else ""
    print(f"  {status} {label}{suffix}")
    return ok


def check_anthropic() -> bool:
    """Verify ANTHROPIC_API_KEY is set and makes a real 1-token API call."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return _check("ANTHROPIC_API_KEY", False, "environment variable not set")

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1,
            messages=[{"role": "user", "content": "Hi"}],
        )
        return _check("ANTHROPIC_API_KEY", True, "authenticated successfully")
    except Exception as e:
        return _check("ANTHROPIC_API_KEY", False, str(e))


def check_openai() -> bool:
    """Verify OPENAI_API_KEY is set and makes a real 1-token API call."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return _check("OPENAI_API_KEY", False, "environment variable not set")

    try:
        import openai

        client = openai.OpenAI(api_key=api_key)
        client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=1,
            messages=[{"role": "user", "content": "Hi"}],
        )
        return _check("OPENAI_API_KEY", True, "authenticated successfully")
    except Exception as e:
        return _check("OPENAI_API_KEY", False, str(e))


def check_hf_token() -> bool:
    """Verify HF_TOKEN is set."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        return _check("HF_TOKEN", False, "environment variable not set")
    return _check("HF_TOKEN", True, "token present")


def check_pubmedqa() -> bool:
    """Verify PubMedQA loads correctly (first 5 examples)."""
    try:
        from datasets import load_dataset

        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled")
        sample = list(ds["train"])[:5]
        assert len(sample) == 5
        assert "question" in sample[0]
        assert "context" in sample[0]
        return _check("PubMedQA dataset", True, f"loaded 5 examples from {len(ds['train'])} total")
    except Exception as e:
        return _check("PubMedQA dataset", False, str(e))


def check_hhem() -> bool:
    """Verify the HHEM model loads and can score one pair."""
    try:
        from transformers import AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(
            "vectara/hallucination_evaluation_model",
            trust_remote_code=True,
        )
        scores = model.predict([("The sky is blue.", "The sky is blue.")])
        assert len(scores) == 1
        assert 0.0 <= float(scores[0]) <= 1.0
        return _check(
            "HHEM model (vectara)", True, f"score for consistent pair: {float(scores[0]):.3f}"
        )
    except Exception as e:
        return _check("HHEM model (vectara)", False, str(e))


def check_bm25() -> bool:
    """Verify rank-bm25 builds an index and retrieves a result."""
    try:
        from rank_bm25 import BM25Okapi

        corpus = [
            "aspirin reduces platelet aggregation",
            "metformin lowers blood sugar",
            "statins reduce cholesterol",
            "beta blockers slow heart rate",
            "ACE inhibitors prevent kidney damage",
        ]
        tokenized = [doc.lower().split() for doc in corpus]
        index = BM25Okapi(tokenized)
        scores = index.get_scores("aspirin heart".split())
        assert len(scores) == 5
        return _check("rank-bm25", True, "index built and scored successfully")
    except Exception as e:
        return _check("rank-bm25", False, str(e))


def main() -> int:
    """Run all checks and return exit code."""
    print("\nBioRAG-Eval Setup Validation")
    print("=" * 40)

    checks = [
        ("API Keys", [check_anthropic, check_openai, check_hf_token]),
        ("Datasets", [check_pubmedqa]),
        ("Models", [check_hhem]),
        ("Libraries", [check_bm25]),
    ]

    all_passed = True
    for section, fns in checks:
        print(f"\n{section}:")
        for fn in fns:
            if not fn():
                all_passed = False

    print("\n" + "=" * 40)
    if all_passed:
        print("All checks passed. Ready to run evaluation.")
        return 0
    else:
        print("Setup incomplete. Fix the above errors.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
