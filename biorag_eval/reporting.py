"""Result serialisation, CSV generation, and figure creation for BioRAG-Eval.

All file I/O for evaluation outputs goes through this module.
The pipeline never writes files directly.
"""

import json
import logging
from pathlib import Path

import pandas as pd

from biorag_eval.data.schema import EvalResult, RunSummary

logger = logging.getLogger(__name__)


def save_results(results: list[EvalResult], path: Path) -> None:
    """Save a list of EvalResult objects to a UTF-8 JSON file.

    Args:
        results: List of EvalResult objects to serialise.
        path: Output file path (parent directory must exist).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    data = [r.model_dump() for r in results]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Saved {len(results)} results to {path}")


def load_results(path: Path) -> list[EvalResult]:
    """Load and validate EvalResult objects from a JSON file.

    Args:
        path: Path to a previously saved results JSON file.

    Returns:
        List of validated EvalResult objects.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    results = [EvalResult(**item) for item in raw]
    logger.info(f"Loaded {len(results)} results from {path}")
    return results


def generate_summary_csv(summaries: list[RunSummary], path: Path) -> None:
    """Write or append RunSummary objects to the master summary CSV.

    If the CSV already exists, new rows are appended (deduplication by
    model + dataset + condition). If it does not exist, it is created.

    Args:
        summaries: List of RunSummary objects to add.
        path: Path to summary.csv.
    """
    records = []
    for s in summaries:
        records.append(
            {
                "model": s.model,
                "dataset": s.dataset,
                "condition": s.condition,
                "n_total": s.n_total,
                "n_parsed": s.n_parsed,
                "accuracy": round(s.accuracy * 100, 2),
                "mean_faithfulness": round(s.mean_faithfulness, 4),
                "hallucination_rate": round(s.hallucination_rate * 100, 2),
                "parse_failure_rate": round(s.parse_failure_rate * 100, 2),
            }
        )

    new_df = pd.DataFrame(records)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        existing_df = pd.read_csv(path)
        # Drop rows being overwritten (same model+dataset+condition)
        key_cols = ["model", "dataset", "condition"]
        mask = existing_df.set_index(key_cols).index.isin(
            new_df.set_index(key_cols).index
        )
        existing_df = existing_df[~mask]
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.sort_values(["dataset", "model", "condition"], inplace=True)
    combined.to_csv(path, index=False)
    logger.info(f"Summary CSV updated at {path} ({len(combined)} rows total)")


def generate_markdown_table(summaries: list[RunSummary]) -> str:
    """Return a Markdown table of all RunSummary results.

    Args:
        summaries: List of RunSummary objects to display.

    Returns:
        Formatted Markdown table string.
    """
    header = (
        "| Model | Dataset | Condition | Accuracy (%) | "
        "Faithfulness | Hallucination Rate (%) | N |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for s in summaries:
        rows.append(
            f"| {s.model} | {s.dataset} | {s.condition} "
            f"| {s.accuracy * 100:.1f} "
            f"| {s.mean_faithfulness:.3f} "
            f"| {s.hallucination_rate * 100:.1f} "
            f"| {s.n_total} |"
        )
    return header + "\n".join(rows)


def generate_figures(summaries: list[RunSummary], output_dir: Path) -> None:
    """Generate and save evaluation bar charts as PNG files.

    Produces two figures:
    1. Accuracy by model × condition
    2. Faithfulness by model × condition

    Args:
        summaries: List of RunSummary objects.
        output_dir: Directory where PNG files are written.
    """
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")  # Non-interactive backend — no display needed
    import matplotlib.pyplot as plt  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    output_dir.mkdir(parents=True, exist_ok=True)

    models = sorted({s.model for s in summaries})
    conditions = ["rag", "norag"]
    x = np.arange(len(models))
    width = 0.35

    def _make_bar_chart(
        metric_key: str,
        ylabel: str,
        title: str,
        filename: str,
        scale: float = 1.0,
    ) -> None:
        fig, ax = plt.subplots(figsize=(10, 6))
        for i, cond in enumerate(conditions):
            vals = []
            for m in models:
                match = next(
                    (s for s in summaries if s.model == m and s.condition == cond), None
                )
                vals.append(getattr(match, metric_key, 0.0) * scale if match else 0.0)
            offset = (i - 0.5) * width
            ax.bar(x + offset, vals, width, label=cond.upper())

        ax.set_xlabel("Model")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=20, ha="right")
        ax.legend()
        ax.set_ylim(0, 1.1 * scale if scale > 1 else 1.1)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=150)
        plt.close(fig)
        logger.info(f"Saved figure: {output_dir / filename}")

    _make_bar_chart("accuracy", "Accuracy (%)", "Answer Accuracy by Model", "accuracy.png", 100)
    _make_bar_chart(
        "mean_faithfulness",
        "Faithfulness Score",
        "Mean Faithfulness Score by Model",
        "faithfulness.png",
    )
