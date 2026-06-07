---
title: BioRAG-Eval Leaderboard
emoji: 🔬
colorFrom: blue
colorTo: teal
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: true
---

# BioRAG-Eval Leaderboard

An interactive leaderboard for the BioRAG-Eval benchmark, which measures faithfulness and hallucination in retrieval-augmented biomedical question answering.

## What This Benchmark Measures

BioRAG-Eval evaluates how faithfully large language models answer biomedical yes/no/maybe questions when given retrieved PubMed abstracts as context. Models are compared under two conditions:

- **RAG condition:** Model receives top-3 BM25-retrieved PubMed abstracts as context
- **No-RAG condition:** Model answers from its training knowledge alone (no context)

The **retrieval impact delta** (RAG minus no-RAG) measures whether retrieval actually helps.

## Metrics

| Metric | Description |
|---|---|
| Accuracy (%) | Fraction of correctly classified yes/no/maybe answers |
| Faithfulness | Mean HHEM-2.1-Open score (0–1, higher = more faithful) |
| Hallucination Rate (%) | Fraction of answers with HHEM score < 0.5 |
| N | Number of test examples evaluated |

## How to Add Your Model

See [github.com/kushkaveh/biorag-eval](https://github.com/kushkaveh/biorag-eval) for full instructions. In brief:

1. Run `python scripts/run_eval.py --model YOUR_MODEL --dataset pubmedqa --condition both --n 500`
2. Submit a pull request with your results JSON and updated `summary.csv`
3. Results are reviewed for reproducibility before being added here

## Disclaimer

> BioRAG-Eval evaluates language models on benchmark datasets for research purposes only. No results from this project should be interpreted as validation for clinical use. Models evaluated here have not undergone clinical validation and must not be used to inform medical diagnosis, treatment, or patient care. All findings are research measurements intended to advance the field of biomedical NLP evaluation.

## Source

[github.com/kushkaveh/biorag-eval](https://github.com/kushkaveh/biorag-eval) — MIT License
