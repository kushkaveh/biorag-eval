"""Full evaluation matrix runner for BioRAG-Eval.

Runs all models × both conditions × all datasets. Generates results/summary.csv
and prints a final results table.

Usage:
    python scripts/run_all.py --n 500
    python scripts/run_all.py --n 5 --dry-run   # Quick smoke test
"""

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from biorag_eval import config
from biorag_eval.evaluation.metrics import compute_retrieval_delta, compute_run_summary
from biorag_eval.pipeline import EvaluationPipeline
from biorag_eval.reporting import (
    generate_figures,
    generate_markdown_table,
    generate_summary_csv,
    save_results,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the full BioRAG-Eval matrix: all models × all conditions × all datasets."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=config.DEFAULT_N_EXAMPLES,
        help="Number of examples per condition (default: 500)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use n=5, skip faithfulness scoring. For rapid testing only.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["pubmedqa"],
        choices=list(config.DATASETS.keys()),
        help="Datasets to evaluate (default: pubmedqa)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(config.MODELS.keys()),
        choices=list(config.MODELS.keys()),
        help="Models to evaluate (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.EVAL_SEED,
        help="Random seed (default: 42)",
    )
    return parser.parse_args()


def _has_api_key(model_id: str) -> bool:
    """Return True if the required API key for this model is set."""
    env_var = config.MODELS[model_id]["api_key_env"]
    return bool(os.environ.get(env_var))


def main() -> None:
    """Run the full evaluation matrix."""
    args = parse_args()

    n = 5 if args.dry_run else args.n
    if args.dry_run:
        logger.info("DRY RUN mode: n=5, quick test only")

    all_summaries = []
    skipped_models = []

    for dataset in args.datasets:
        logger.info(f"\n{'='*60}\nDataset: {dataset}\n{'='*60}")
        output_dir = config.RESULTS_DIR / dataset
        output_dir.mkdir(parents=True, exist_ok=True)

        for model_id in args.models:
            if not _has_api_key(model_id):
                logger.warning(
                    f"Skipping {model_id}: "
                    f"{config.MODELS[model_id]['api_key_env']} not set"
                )
                skipped_models.append(model_id)
                continue

            for condition in ["rag", "norag"]:
                logger.info(f"\nRunning: {model_id} | {dataset} | {condition}")

                try:
                    pipeline = EvaluationPipeline(
                        model_id=model_id,
                        dataset=dataset,
                        condition=condition,  # type: ignore[arg-type]
                        n=n,
                        seed=args.seed,
                    )
                    results = pipeline.run()

                    model_slug = model_id.replace("/", "-")
                    save_results(results, output_dir / f"{model_slug}_{condition}.json")

                    summary = compute_run_summary(results, model_id, dataset, condition)
                    all_summaries.append(summary)
                    logger.info(
                        f"  Accuracy={summary.accuracy*100:.1f}% "
                        f"Faithfulness={summary.mean_faithfulness:.3f} "
                        f"Hallucination={summary.hallucination_rate*100:.1f}%"
                    )

                except Exception as exc:
                    logger.error(f"FAILED: {model_id} | {dataset} | {condition}: {exc!r}")
                    continue

    # ------------------------------------------------------------------
    # Generate outputs
    # ------------------------------------------------------------------
    if not all_summaries:
        logger.warning("No summaries to report. All models may have been skipped.")
        return

    csv_path = config.RESULTS_DIR / "summary.csv"
    generate_summary_csv(all_summaries, csv_path)

    figures_dir = config.FIGURES_DIR
    try:
        generate_figures(all_summaries, figures_dir)
    except Exception as exc:
        logger.warning(f"Figure generation failed: {exc!r}")

    # Print retrieval deltas
    print(f"\n{'='*60}")
    print("Retrieval Impact Deltas (RAG - no-RAG)")
    print(f"{'='*60}")
    for dataset in args.datasets:
        for model_id in args.models:
            rag = next(
                (s for s in all_summaries if s.model == model_id
                 and s.dataset == dataset and s.condition == "rag"),
                None,
            )
            norag = next(
                (s for s in all_summaries if s.model == model_id
                 and s.dataset == dataset and s.condition == "norag"),
                None,
            )
            if rag and norag:
                delta = compute_retrieval_delta(rag, norag)
                print(
                    f"  {model_id:<25} | {dataset} | "
                    f"acc_delta={delta['accuracy_delta']:+.3f} "
                    f"faith_delta={delta['faithfulness_delta']:+.4f}"
                )

    # Print final Markdown table
    print(f"\n{'='*60}")
    print("Results Summary (Markdown)")
    print(f"{'='*60}")
    print(generate_markdown_table(all_summaries))

    if skipped_models:
        print(f"\nSkipped models (missing API keys): {sorted(set(skipped_models))}")

    print(f"\nFull results saved to: {csv_path.absolute()}")


if __name__ == "__main__":
    main()
