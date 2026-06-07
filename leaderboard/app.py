"""BioRAG-Eval Leaderboard — Gradio application.

Displays a sortable, filterable table of evaluation results from results/summary.csv.
Run locally: gradio leaderboard/app.py
Deploy: push leaderboard/ to a Hugging Face Space.
"""

from pathlib import Path

import gradio as gr
import pandas as pd

DISCLAIMER = (
    "**Disclaimer:** BioRAG-Eval evaluates language models on benchmark datasets "
    "for research purposes only. No results from this project should be interpreted "
    "as validation for clinical use. Models evaluated here have not undergone clinical "
    "validation and must not be used to inform medical diagnosis, treatment, or patient "
    "care. All findings are research measurements intended to advance the field of "
    "biomedical NLP evaluation."
)

DESCRIPTION = (
    "BioRAG-Eval measures how faithfully large language models answer biomedical "
    "yes/no/maybe questions when given retrieved PubMed abstracts as context. "
    "Models are evaluated under both RAG (retrieval-augmented) and no-RAG conditions "
    "using BM25 retrieval over PubMedQA and HHEM-2.1-Open for automatic faithfulness scoring."
)

HOW_TO_ADD = """
## How to Add Your Model

1. Clone the repository: `git clone https://github.com/kushkaveh/biorag-eval.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Set your API keys in `.env`
4. Run the evaluation harness:
   ```bash
   python scripts/run_eval.py --model YOUR_MODEL_ID --dataset pubmedqa --condition both --n 500
   ```
5. Submit a pull request with:
   - Your results JSON in `results/pubmedqa/`
   - An updated `results/summary.csv`
   - Model details added to `biorag_eval/config.py`

Results are reviewed for reproducibility before being added to the leaderboard.
"""

RESULTS_CSV = Path(__file__).parent.parent / "results" / "summary.csv"


def load_results() -> pd.DataFrame:
    """Load summary.csv or return an empty placeholder DataFrame."""
    if not RESULTS_CSV.exists():
        return pd.DataFrame(
            columns=[
                "Model", "Dataset", "Condition", "Accuracy (%)",
                "Faithfulness", "Hallucination Rate (%)", "N",
            ]
        )

    df = pd.read_csv(RESULTS_CSV)

    # Rename columns for display
    rename_map = {
        "model": "Model",
        "dataset": "Dataset",
        "condition": "Condition",
        "accuracy": "Accuracy (%)",
        "mean_faithfulness": "Faithfulness",
        "hallucination_rate": "Hallucination Rate (%)",
        "n_total": "N",
    }
    df = df.rename(columns=rename_map)

    # Select display columns
    display_cols = [
        "Model", "Dataset", "Condition", "Accuracy (%)",
        "Faithfulness", "Hallucination Rate (%)", "N",
    ]
    available = [c for c in display_cols if c in df.columns]
    return df[available].sort_values(["Dataset", "Model", "Condition"])


def build_interface() -> gr.Blocks:
    """Build and return the Gradio interface."""
    with gr.Blocks(title="BioRAG-Eval Leaderboard") as demo:
        gr.Markdown("# BioRAG-Eval Leaderboard")
        gr.Markdown(f"> {DISCLAIMER}")
        gr.Markdown(DESCRIPTION)

        gr.Markdown("## Results")
        gr.Markdown(
            "Sort by any column by clicking the column header. "
            "Filter by typing in the search box above each column."
        )

        results_table = gr.Dataframe(
            value=load_results(),
            interactive=False,
            wrap=True,
        )

        refresh_btn = gr.Button("Refresh Results")
        refresh_btn.click(fn=load_results, outputs=results_table)

        gr.Markdown(HOW_TO_ADD)

        gr.Markdown(
            "---\n"
            "**Source:** [github.com/kushkaveh/biorag-eval](https://github.com/kushkaveh/biorag-eval) "
            "| **License:** MIT"
        )

    return demo


if __name__ == "__main__":
    demo = build_interface()
    demo.launch()
