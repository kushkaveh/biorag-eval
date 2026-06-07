# BioRAG-Eval

> Benchmarking faithfulness and hallucination in retrieval-augmented biomedical question answering

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://github.com/kushkaveh/biorag-eval/actions/workflows/smoke_test.yml/badge.svg)](https://github.com/kushkaveh/biorag-eval/actions/workflows/smoke_test.yml)

> **Disclaimer:** BioRAG-Eval evaluates language models on benchmark datasets for research purposes only. No results from this project should be interpreted as validation for clinical use. Models evaluated here have not undergone clinical validation and must not be used to inform medical diagnosis, treatment, or patient care. All findings are research measurements intended to advance the field of biomedical NLP evaluation.

---

## Abstract

BioRAG-Eval is an open evaluation framework that measures how faithfully large language models answer biomedical yes/no/maybe questions when given retrieved PubMed abstracts as context. Using BM25 retrieval over PubMedQA and HHEM-2.1-Open for automated faithfulness scoring, we compare four models — Claude Sonnet, GPT-4o-mini, BioMistral-7B, and Llama-3.1-8B-Instruct — under matched retrieval-augmented (RAG) and non-RAG conditions across 500 standardised test examples. We report answer accuracy, mean faithfulness score, hallucination rate, and retrieval impact delta (RAG − no-RAG) for each model. All code, data loading scripts, and results are publicly available and reproducible with a single command.

---

## Results

Results are populated after running `python scripts/run_all.py --n 500` with valid API keys. See [`results/summary.csv`](results/README.md) for the live output.

| Model | Condition | Accuracy (%) | Faithfulness | Hallucination Rate (%) | N |
|:------|:----------|-------------:|-------------:|-----------------------:|--:|
| claude-sonnet-4-6 | rag | — | — | — | 500 |
| claude-sonnet-4-6 | norag | — | — | — | 500 |
| gpt-4o-mini | rag | — | — | — | 500 |
| gpt-4o-mini | norag | — | — | — | 500 |
| biomistral-7b | rag | — | — | — | 500 |
| biomistral-7b | norag | — | — | — | 500 |
| llama-3.1-8b | rag | — | — | — | 500 |
| llama-3.1-8b | norag | — | — | — | 500 |

*Dashes indicate evaluation not yet run. Accuracy is measured only over parsed examples; hallucination rate uses HHEM threshold 0.5.*

---

## Research Question

> When given retrieved biomedical literature as context, do LLMs faithfully answer questions based on that evidence — or do they hallucinate, contradict sources, or ignore the context entirely? And does retrieval actually help?

---

## Why This Matters

Clinicians, researchers, and health-tech builders are deploying RAG pipelines over biomedical literature today. There is no open, model-agnostic, reproducible benchmark that measures faithfulness specifically in this domain. BioRAG-Eval fills that gap with a methodology any researcher can rerun, extend, or cite.

---

## Methodology

```
Question text
      │
      ▼
 BM25 retrieval over 500 PubMedQA training abstracts (rank-bm25)
      │
      ▼
 Top-3 abstracts assembled as context (≤ 2,000 words)
      │
      ├── RAG condition ──────────────────────────────────┐
      │   context = retrieved abstracts                   │
      └── no-RAG condition ──────────────────────────────┤
          context = ""                                    │
                                                          ▼
                                           LLM → "Yes" / "No" / "Maybe"
                                                          │
                              ┌───────────────────────────┤
                              ▼                           ▼
                    Accuracy vs gold label    HHEM-2.1-Open faithfulness score
```

**Retrieval:** `BM25Okapi` index over the `long_answer` (abstract conclusion) of 500 training examples. Top-3 results concatenated with `---` separators, truncated to 2,000 words.

**Prompt:** Identical system + user template across all four models. Temperature 0.0 for deterministic outputs. Max tokens 10.

**Faithfulness:** [`vectara/hallucination_evaluation_model`](https://huggingface.co/vectara/hallucination_evaluation_model) (HHEM-2.1-Open). Score ∈ [0, 1]; examples with score < 0.5 are classified as hallucinated.

**Retrieval impact delta:**
- Δ accuracy = accuracy_RAG − accuracy_no-RAG
- Δ faithfulness = faithfulness_RAG − faithfulness_no-RAG
- Positive Δ = retrieval helped; negative Δ = retrieval hurt (a genuine finding worth reporting)

Full pipeline details: [`docs/methodology.md`](docs/methodology.md)

---

## Datasets

| Dataset | HuggingFace ID | Task | Split used | N |
|:--------|:---------------|:-----|:-----------|--:|
| PubMedQA | [`qiaojin/PubMedQA`](https://huggingface.co/datasets/qiaojin/PubMedQA) (`pqa_labeled`) | Yes / No / Maybe | Last 500 by sorted pubid | 500 |
| MedQA *(Phase 2)* | [`bigbio/med_qa`](https://huggingface.co/datasets/bigbio/med_qa) | Multiple choice (USMLE) | Test split | TBD |

The 500 training-split examples serve as the BM25 retrieval corpus. The 500 test-split examples are evaluated. The split is deterministic (sort all 1,000 examples by `pubid` string; last 500 = test) and requires no hardcoded ID list.

---

## Models

| Internal ID | API / Library | Model string | Notes |
|:------------|:--------------|:-------------|:------|
| `claude-sonnet-4-6` | `anthropic` SDK | `claude-sonnet-4-6` | Primary model |
| `gpt-4o-mini` | `openai` SDK | `gpt-4o-mini` | Commercial comparison |
| `biomistral-7b` | HF Inference API | `BioMistral/BioMistral-7B` | Biomedical domain-adapted |
| `llama-3.1-8b` | HF Inference API | `meta-llama/Meta-Llama-3.1-8B-Instruct` | General open-weight baseline |

All models use the same prompt template. Adding a new model requires only implementing `ModelAdapter.generate()` — see [`biorag_eval/models/base.py`](biorag_eval/models/base.py).

---

## Evaluation Metrics

**Answer accuracy** — fraction of correctly classified examples among those with a parseable output:

$$\text{accuracy} = \frac{|\{i : \hat{y}_i = y_i,\ \hat{y}_i \neq \varnothing\}|}{|\{i : \hat{y}_i \neq \varnothing\}|}$$

**HHEM faithfulness score** — mean cross-encoder score where higher = more faithful:

$$\bar{s} = \frac{1}{N} \sum_{i=1}^{N} \text{HHEM}(c_i,\ \hat{y}_i)$$

**Hallucination rate** — fraction of examples below the faithfulness threshold:

$$\text{hallucination rate} = \frac{|\{i : \text{HHEM}(c_i, \hat{y}_i) < 0.5\}|}{N}$$

**Retrieval impact delta:**

$$\Delta_{\text{acc}} = \text{acc}_{\text{RAG}} - \text{acc}_{\text{no-RAG}}, \quad \Delta_{\text{faith}} = \bar{s}_{\text{RAG}} - \bar{s}_{\text{no-RAG}}$$

---

## Reproducing the Results

### 1. Clone and install

```bash
git clone https://github.com/kushkaveh/biorag-eval.git
cd biorag-eval
pip install -r requirements.txt -r requirements-dev.txt
```

### 2. Set API keys

```bash
# .env is git-ignored — never committed
cat > .env <<EOF
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
HF_TOKEN=hf_...
EOF
```

### 3. Validate your setup

```bash
python scripts/validate_setup.py
```

This checks all three API keys, confirms PubMedQA loads correctly, verifies HHEM can score a test pair, and confirms BM25 indexing works. Prints `[PASS]` / `[FAIL]` for each check.

### 4. Run the full evaluation matrix

```bash
# Full run — all 4 models × 2 conditions × 500 examples (~2–3 hours)
python scripts/run_all.py --n 500

# Single model, quick test (20 examples)
python scripts/run_eval.py --model claude-sonnet-4-6 --dataset pubmedqa --n 20

# Dry run (5 examples, no faithfulness scoring)
python scripts/run_all.py --dry-run
```

### 5. Run the test suite

```bash
# Fast tests — no API calls, no model downloads (~0.3 seconds)
pytest tests/ -v -m "not slow"

# Full test suite including HHEM model test (~5 minutes, requires HF_TOKEN)
pytest tests/ -v
```

---

## Repository Structure

```
biorag-eval/
├── biorag_eval/              # Main Python package
│   ├── config.py             # All constants (models, paths, hyperparameters)
│   ├── data/
│   │   ├── loader.py         # PubMedQA loading and deterministic split
│   │   └── schema.py         # Pydantic v2 models (Question, EvalResult, …)
│   ├── retrieval/
│   │   └── bm25.py           # BM25Okapi retriever
│   ├── models/
│   │   ├── base.py           # Abstract ModelAdapter + shared prompt template
│   │   ├── anthropic_adapter.py
│   │   ├── openai_adapter.py
│   │   └── hf_adapter.py
│   ├── evaluation/
│   │   ├── accuracy.py       # Answer parsing and accuracy computation
│   │   ├── faithfulness.py   # HHEM-2.1-Open scorer
│   │   └── metrics.py        # RunSummary aggregation, retrieval delta
│   ├── pipeline.py           # End-to-end evaluation orchestrator
│   └── reporting.py          # JSON/CSV/Markdown/figure output
├── scripts/
│   ├── run_eval.py           # Single-model CLI
│   ├── run_all.py            # Full matrix CLI
│   └── validate_setup.py     # Pre-flight checks
├── tests/                    # 44 unit tests, all offline (mocked API calls)
│   └── fixtures/
│       └── sample_pubmedqa.json   # 10 hardcoded examples for offline testing
├── results/                  # Evaluation outputs (JSON excluded from git)
│   └── summary.csv           # Master results table (committed)
├── leaderboard/              # Gradio app for HuggingFace Spaces
│   └── app.py
├── docs/
│   ├── methodology.md        # Full pipeline and scoring details
│   ├── limitations.md        # Known limitations and caveats
│   └── report/
│       └── report.md         # arXiv-style technical report
└── .github/workflows/
    └── smoke_test.yml        # CI: pytest + ruff on every push
```

---

## Results File Format

Each run produces a JSON file in `results/{dataset}/` with one `EvalResult` per evaluated question:

```json
{
  "question_id": "14499984",
  "question": "Is metformin effective for weight loss in non-diabetic obese patients?",
  "gold_answer": "maybe",
  "retrieved_contexts": ["abstract 1 text ...", "abstract 2 text ...", "abstract 3 text ..."],
  "condition": "rag",
  "model": "claude-sonnet-4-6",
  "raw_output": "Maybe",
  "parsed_answer": "maybe",
  "latency_ms": 312.4,
  "is_correct": true,
  "faithfulness_score": 0.84,
  "is_hallucinated": false
}
```

The master `results/summary.csv` aggregates all runs and is the source for the leaderboard.

---

## Limitations

See [`docs/limitations.md`](docs/limitations.md) for a full discussion. Key caveats:

- **BM25 is a weak retriever** — dense retrieval would likely produce different retrieval impact findings
- **PubMedQA is a simplified task** — yes/no/maybe classification is not representative of real clinical QA complexity
- **HHEM calibration** — the model was trained primarily on summarisation data; its calibration for one-word QA hypotheses is imperfect
- **API models change** — closed-source model versions may be updated without notice; pin evaluation dates
- **Dataset contamination** — post-2019 training data may include PubMedQA examples

---

## Responsible Use

BioRAG-Eval is a research benchmark. It does not make clinical claims, diagnose, treat, or advise patients. All outputs are research measurements. **No model evaluated here should be used in a clinical setting without independent clinical validation.**

---

## Contributing

Contributions are welcome. To add a new model:

1. Implement `ModelAdapter` in `biorag_eval/models/your_adapter.py`
2. Register it in `biorag_eval/config.py` under `MODELS`
3. Add it to the `get_adapter()` factory in `biorag_eval/models/__init__.py`
4. Run `pytest tests/ -v -m "not slow"` to verify nothing is broken
5. Run the evaluation harness and submit a PR with results JSON + updated `summary.csv`

---

## Citation

If you use BioRAG-Eval in your research, please cite:

```bibtex
@software{kaveh2025biorageval,
  author    = {Kaveh, Koosha},
  title     = {{BioRAG-Eval}: Benchmarking Faithfulness and Hallucination in
               Retrieval-Augmented Biomedical Question Answering},
  year      = {2025},
  url       = {https://github.com/kushkaveh/biorag-eval},
  license   = {MIT}
}
```

---

## License

[MIT License](LICENSE) — free to use, modify, and distribute with attribution.
