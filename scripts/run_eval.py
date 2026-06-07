"""CLI entry point for a single model evaluation run.

Usage:
    python scripts/run_eval.py --model claude-sonnet-4-6 --dataset pubmedqa \\
        --condition rag --n 500 --output results/pubmedqa/

    python scripts/run_eval.py --model claude-sonnet-4-6 --dataset pubmedqa --n 20
"""

import argparse
import logging
import os
import sys
from pathlib import Path

# Ensure repo root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from biorag_eval import config
from biorag_eval.evaluation.metrics import compute_retrieval_delta, compute_run_summary
from biorag_eval.pipeline import EvaluationPipeline
from biorag_eval.reporting import generate_summary_csv, save_results

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run BioRAG-Eval for a single model and dataset."
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=list(config.MODELS.keys()),
        help="Model to evaluate",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list(config.DATASETS.keys()),
        help="Dataset to use",
    )
    parser.add_argument(
        "--condition",
        default="both",
        choices=["rag", "norag", "both"],
        help="Retrieval condition (default: both)",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=config.DEFAULT_N_EXAMPLES,
        help="Number of examples to evaluate (default: 500)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: results/{dataset}/)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.EVAL_SEED,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


def _check_api_key(model_id: str) -> None:
    """Raise EnvironmentError if the required API key is not set."""
    model_info = config.MODELS[model_id]
    env_var = model_info["api_key_env"]
    if not os.environ.get(env_var):
        raise OSError(
            f"Model '{model_id}' requires {env_var} to be set in the environment."
        )


def run_condition(
    model_id: str,
    dataset: str,
    condition: str,
    n: int,
    seed: int,
    output_dir: Path,
) -> None:
    """Run a single condition and save results."""
    pipeline = EvaluationPipeline(
        model_id=model_id,
        dataset=dataset,
        condition=condition,  # type: ignore[arg-type]
        n=n,
        seed=seed,
    )
    results = pipeline.run()

    # Save per-example results
    model_slug = model_id.replace("/", "-")
    output_path = output_dir / f"{model_slug}_{condition}.json"
    save_results(results, output_path)

    # Compute and display summary
    summary = compute_run_summary(results, model_id, dataset, condition)
    print(f"\n{'='*60}")
    print(f"Results: {model_id} | {dataset} | {condition}")
    print(f"{'='*60}")
    print(f"  N total:            {summary.n_total}")
    print(f"  N parsed:           {summary.n_parsed}")
    print(f"  Accuracy:           {summary.accuracy * 100:.1f}%")
    print(f"  Mean faithfulness:  {summary.mean_faithfulness:.3f}")
    print(f"  Hallucination rate: {summary.hallucination_rate * 100:.1f}%")
    print(f"  Parse failure rate: {summary.parse_failure_rate * 100:.1f}%")
    print(f"  Per-class accuracy: {summary.per_class_accuracy}")

    # Append to summary CSV
    csv_path = config.RESULTS_DIR / "summary.csv"
    generate_summary_csv([summary], csv_path)


def main() -> None:
    """Parse arguments and run the evaluation."""
    args = parse_args()

    _check_api_key(args.model)

    output_dir = args.output or (config.RESULTS_DIR / args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)

    conditions = ["rag", "norag"] if args.condition == "both" else [args.condition]

    summaries = []
    for condition in conditions:
        run_condition(
            model_id=args.model,
            dataset=args.dataset,
            condition=condition,
            n=args.n,
            seed=args.seed,
            output_dir=output_dir,
        )
        summaries.append(condition)

    if len(summaries) == 2:
        # Both conditions run — compute and display retrieval delta
        from biorag_eval.reporting import load_results

        model_slug = args.model.replace("/", "-")
        rag_results = load_results(output_dir / f"{model_slug}_rag.json")
        norag_results = load_results(output_dir / f"{model_slug}_norag.json")

        rag_summary = compute_run_summary(rag_results, args.model, args.dataset, "rag")
        norag_summary = compute_run_summary(norag_results, args.model, args.dataset, "norag")
        delta = compute_retrieval_delta(rag_summary, norag_summary)

        print(f"\n{'='*60}")
        print(f"Retrieval Impact Delta ({args.model})")
        print(f"{'='*60}")
        print(f"  Accuracy delta:           {delta['accuracy_delta']:+.3f}")
        print(f"  Faithfulness delta:       {delta['faithfulness_delta']:+.4f}")
        print(f"  Hallucination rate delta: {delta['hallucination_rate_delta']:+.3f}")
        positive = "RAG HELPED" if delta["accuracy_delta"] > 0 else "RAG HURT or NEUTRAL"
        print(f"  Overall:                  {positive}")


if __name__ == "__main__":
    main()
