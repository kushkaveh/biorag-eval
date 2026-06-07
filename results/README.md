# Results Directory

This directory contains evaluation outputs from BioRAG-Eval runs.

## File Structure

```
results/
├── summary.csv              # Master table of all runs (committed)
├── pubmedqa/
│   ├── claude-sonnet-4-6_rag.json
│   ├── claude-sonnet-4-6_norag.json
│   ├── gpt-4o-mini_rag.json
│   ├── gpt-4o-mini_norag.json
│   ├── biomistral-7b_rag.json
│   ├── biomistral-7b_norag.json
│   ├── llama-3.1-8b_rag.json
│   └── llama-3.1-8b_norag.json
└── medqa/              # Phase 2 results
```

## File Formats

### summary.csv

Columns:
- `model` — Model ID string
- `dataset` — Dataset name
- `condition` — `rag` or `norag`
- `n_total` — Total examples attempted
- `n_parsed` — Examples with parseable answers
- `accuracy` — Answer accuracy (percentage)
- `mean_faithfulness` — Mean HHEM faithfulness score
- `hallucination_rate` — Fraction hallucinated (percentage)
- `parse_failure_rate` — Fraction of unparseable outputs (percentage)

### Per-model JSON files

Each file is a UTF-8 JSON array of `EvalResult` objects. Schema:

```json
{
  "question_id": "string",
  "question": "string",
  "gold_answer": "yes|no|maybe",
  "retrieved_contexts": ["string", "string", "string"],
  "condition": "rag|norag",
  "model": "string",
  "raw_output": "string",
  "parsed_answer": "yes|no|maybe|null",
  "latency_ms": 342.1,
  "is_correct": true,
  "faithfulness_score": 0.87,
  "is_hallucinated": false
}
```

## Notes

- Per-model JSON files are excluded from git (see `.gitignore`). Only `summary.csv` is committed.
- All JSON files use UTF-8 encoding with `indent=2`.
- The `summary.csv` is the canonical source for the leaderboard.
