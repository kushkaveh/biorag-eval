# BioRAG-Eval Methodology

## 1. Overview

BioRAG-Eval evaluates large language models on their ability to answer biomedical yes/no/maybe questions faithfully when given retrieved PubMed abstracts as context. Each model is evaluated under two conditions: RAG (retrieval-augmented) and no-RAG (model knowledge only). The difference between conditions quantifies the retrieval impact.

---

## 2. Dataset

**Primary dataset:** PubMedQA (`qiaojin/PubMedQA`, `pqa_labeled` configuration)

- 1,000 manually annotated yes/no/maybe questions derived from PubMed abstracts
- Each example contains: question text, context sentences from the source abstract, the abstract conclusion (`long_answer`), and a gold `final_decision` label
- We use the HuggingFace `datasets` library to load the data at runtime; raw files are not committed to the repository

**Test/train split:** All 1,000 examples are sorted by `pubid` (string sort), then split deterministically:
- Training set: first 500 examples (used as the BM25 retrieval corpus)
- Test set: last 500 examples (used for evaluation)

This split is reproducible without a hardcoded ID list.

---

## 3. Retrieval Pipeline (BM25)

**Library:** `rank-bm25` (`BM25Okapi`)

**Index construction:**
1. Load the 500 training-split examples
2. For each training example, extract the `long_answer` field (the abstract conclusion)
3. Tokenize by lowercase + whitespace split (no stemming, no stopword removal)
4. Build a `BM25Okapi` index over the tokenized corpus

**Query processing:**
1. For a test question, tokenize the question text using the same tokenizer
2. Call `BM25Okapi.get_scores()` to retrieve BM25 relevance scores for all documents
3. Return the top-`k` documents by score (default `k=3`)

**Context assembly:**
The top-`k` retrieved abstract strings are concatenated with a separator:
```
{abstract_1}

---

{abstract_2}

---

{abstract_3}
```
The assembled context is word-truncated to 2,000 words (a word-level approximation of token count) before being passed to the model.

---

## 4. Prompt Template

All models receive an identical prompt. The system and user turns are:

**System:**
```
You are a precise biomedical question answering system. Answer the question based strictly on the provided context. If the context is empty, answer based on your training knowledge. Respond with ONLY one of: Yes, No, or Maybe. Do not explain your answer.
```

**User:**
```
Context:
{context}

Question: {question}

Answer (Yes, No, or Maybe):
```

The `{context}` field is filled with the assembled retrieved context for the RAG condition, and left empty for the no-RAG condition.

---

## 5. Why Temperature = 0.0

We set temperature to 0.0 for all models to make outputs deterministic. This ensures:
- Results are reproducible across runs
- Comparisons between models are fair (no variance from sampling)
- The evaluation measures model knowledge/reasoning, not output randomness

Note: The Hugging Face Inference API does not accept `temperature=0.0`; we use `temperature=0.01` with `do_sample=False` as the nearest equivalent.

---

## 6. Answer Parsing

Model outputs are parsed with the following algorithm:
1. Strip leading/trailing whitespace
2. Lowercase the entire string
3. Split on the first occurrence of whitespace, comma, or period: `re.split(r"[\s,.]", text)[0]`
4. Match the first token against `{yes, no, maybe}`
5. Return `None` if no match (counted as a parse failure, excluded from accuracy denominator)

Examples:
- `"Yes"` → `yes`
- `"yes, based on..."` → `yes`
- `"No."` → `no`
- `"maybe not"` → `maybe` (first token matches)
- `"I'm not sure"` → `None` (parse failure)

---

## 7. RAG vs No-RAG Experimental Conditions

Each model is evaluated under two conditions:

| Condition | Context in prompt | Faithfulness premise |
|---|---|---|
| `rag` | Top-3 retrieved abstracts (assembled) | The assembled context |
| `norag` | Empty string `""` | The gold `long_answer` field |

The **faithfulness premise** differs by condition. For RAG, we measure whether the model's answer is faithful to the retrieved context. For no-RAG, we measure whether the model's answer is consistent with the gold abstract conclusion (the best available reference when no context is provided).

---

## 8. Faithfulness Scoring (HHEM-2.1-Open)

**Model:** `vectara/hallucination_evaluation_model` via HuggingFace `transformers`

HHEM-2.1-Open is a cross-encoder fine-tuned specifically for hallucination detection. It takes a `(premise, hypothesis)` pair and outputs a score in `[0.0, 1.0]`:
- Score → 1.0: hypothesis is highly faithful to the premise (not hallucinated)
- Score → 0.0: hypothesis contradicts or fabricates information not in the premise (hallucinated)

**Usage:**
```python
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained(
    'vectara/hallucination_evaluation_model',
    trust_remote_code=True
)
score = model.predict([(premise, hypothesis)])[0]
```

**Hallucination threshold:** We classify a response as hallucinated when `score < 0.5`.

**Reported metrics:**
- Mean faithfulness score across all examples
- Hallucination rate: fraction of examples where `score < 0.5`
- Distribution statistics (min, max, p25, p50, p75)

---

## 9. Retrieval Impact Delta

For each model, we compute the retrieval impact as:

```
accuracy_delta     = accuracy_rag     - accuracy_norag
faithfulness_delta = faithfulness_rag - faithfulness_norag
```

A **positive** delta means retrieval helped. A **negative** delta is a genuine finding worth reporting — it indicates that retrieved context either confused the model or introduced irrelevant information.

---

## 10. Reproducibility

The full evaluation can be reproduced with:

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...
export HF_TOKEN=...
python scripts/run_all.py --n 500
```

Fixed random seed `42` is used for test set ordering. All results are saved as UTF-8 JSON with `indent=2`.
