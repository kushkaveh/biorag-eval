# BioRAG-Eval: Benchmarking Faithfulness and Hallucination in Retrieval-Augmented Biomedical Question Answering

**Koosha Kaveh**  
Independent Research  
2025

---

> **Disclaimer:** BioRAG-Eval evaluates language models on benchmark datasets for research purposes only. No results from this project should be interpreted as validation for clinical use. Models evaluated here have not undergone clinical validation and must not be used to inform medical diagnosis, treatment, or patient care. All findings are research measurements intended to advance the field of biomedical NLP evaluation.

---

## Abstract

We present BioRAG-Eval, an open evaluation framework that measures the faithfulness and hallucination behaviour of large language models (LLMs) when answering biomedical yes/no/maybe questions under retrieval-augmented generation (RAG) and non-RAG conditions. Using PubMedQA as our primary benchmark dataset and BM25 retrieval over a corpus of 500 PubMed abstracts, we evaluate four models — Claude Sonnet (Anthropic), GPT-4o-mini (OpenAI), BioMistral-7B, and Llama-3.1-8B-Instruct — across both conditions. Faithfulness is automatically scored using HHEM-2.1-Open (Vectara). We report answer accuracy, mean faithfulness score, hallucination rate, and retrieval impact delta (RAG minus no-RAG) for each model. Full results are available at [TABLE: see results/summary.csv]. The codebase, results, and reproduction instructions are publicly available at https://github.com/kushkaveh/biorag-eval.

---

## 1. Introduction

Large language models are increasingly deployed in biomedical question answering applications, including clinical decision support systems, literature review tools, and patient education platforms. Retrieval-augmented generation has emerged as the dominant paradigm for grounding LLM responses in verifiable sources, reducing hallucination by providing the model with relevant context at inference time.

Despite widespread deployment, there is no widely accepted, model-agnostic, reproducible benchmark that specifically measures **faithfulness** in biomedical RAG settings. Existing biomedical NLP benchmarks (e.g., BioASQ, MedQA, PubMedQA) measure answer accuracy but do not evaluate whether model responses are grounded in the provided context — a critical distinction in safety-sensitive domains.

The central research question of this work is:

> When given retrieved biomedical literature as context, do LLMs faithfully answer questions based on that evidence — or do they hallucinate, contradict sources, or ignore the context entirely? And does retrieval actually help?

We address this question by constructing a rigorous evaluation harness that:
1. Retrieves relevant PubMed abstracts for each question using BM25
2. Prompts models under both RAG and no-RAG conditions
3. Scores answer faithfulness automatically using HHEM-2.1-Open
4. Reports the retrieval impact delta: how much retrieval improves or hurts each model

This work fills a gap in the open biomedical NLP evaluation ecosystem. All code, data loading scripts, and results are reproducible with a single command.

---

## 2. Related Work

**PubMedQA** (Jin et al., 2019) introduced the dataset we use as our primary benchmark. The authors evaluated several classical NLP models and showed that biomedical yes/no/maybe classification is a challenging task, particularly for the "maybe" class.

**RAGTruth** (Niu et al., 2024) is a large-scale benchmark for hallucination in RAG systems across multiple domains. Their work identifies that faithfulness and answer accuracy are distinct: a model can answer correctly while still hallucinating (e.g., citing the right conclusion but fabricating supporting evidence). BioRAG-Eval applies a similar methodology specifically to the biomedical domain.

**HHEM-2.1-Open** (Vectara, 2024) is the hallucination evaluation model we use for automated faithfulness scoring. It builds on prior work in natural language inference and was fine-tuned on (document, summary) consistency data. We extend its use to (context, short answer) pairs in a QA setting.

**BM25** (Robertson and Zaragoza, 2009) is the retrieval baseline we use. Its weaknesses relative to dense retrieval are well-documented; we use it as a reproducible, widely-understood baseline rather than as a state-of-the-art retriever.

The `rank-bm25` Python library (Dohan, 2020) provides the BM25Okapi implementation we use.

---

## 3. Methodology

### 3.1 Dataset

We use PubMedQA (`qiaojin/PubMedQA`, `pqa_labeled` configuration), a benchmark of 1,000 manually annotated biomedical questions. Each example contains:
- A question derived from a PubMed abstract title
- Context sentences from the corresponding abstract
- The abstract conclusion (`long_answer`)
- A gold yes/no/maybe label (`final_decision`)

We sort all 1,000 examples by `pubid` and split deterministically: the first 500 form the training set (used as the BM25 retrieval corpus) and the last 500 form the test set (used for evaluation). This split is fully reproducible without a hardcoded ID list.

### 3.2 Retrieval Pipeline

We build a BM25Okapi index over the `long_answer` fields of the 500 training examples. For each test question, we:
1. Tokenize the question text (lowercase, whitespace split)
2. Retrieve the top-3 documents by BM25 score
3. Concatenate the three retrieved abstract strings with a separator (`\n\n---\n\n`)
4. Truncate the assembled context to 2,000 words (word-level token approximation)

### 3.3 Models

We evaluate four models under a unified `ModelAdapter` interface:

| Model | API | Approximate size |
|---|---|---|
| Claude Sonnet (`claude-sonnet-4-6`) | Anthropic API | ~200B+ |
| GPT-4o-mini | OpenAI API | ~8B (estimated) |
| BioMistral-7B | HF Inference API | 7B |
| Llama-3.1-8B-Instruct | HF Inference API | 8B |

### 3.4 Prompt Template

All models receive an identical system prompt and user-turn format:

**System:**
> You are a precise biomedical question answering system. Answer the question based strictly on the provided context. If the context is empty, answer based on your training knowledge. Respond with ONLY one of: Yes, No, or Maybe. Do not explain your answer.

**User:**
```
Context:
{retrieved_context}

Question: {question}

Answer (Yes, No, or Maybe):
```

Temperature is set to 0.0 (or the nearest equivalent) for all models to ensure deterministic outputs.

### 3.5 Evaluation Metrics

**Answer accuracy:** We extract the first token from the model's output, lowercase it, and map it to `{yes, no, maybe}`. Outputs that cannot be parsed are counted as parse failures and excluded from the accuracy denominator. We report:
- Overall accuracy
- Per-class accuracy (yes, no, maybe)
- Parse failure rate

**Faithfulness (HHEM score):** We score each (premise, hypothesis) pair with HHEM-2.1-Open, where:
- For the RAG condition: premise = assembled retrieved context
- For the no-RAG condition: premise = gold `long_answer`

HHEM outputs a score in [0.0, 1.0] where higher = more faithful. We report mean faithfulness score and hallucination rate (fraction with score < 0.5).

**Retrieval impact delta:**
$$\Delta_{\text{acc}} = \text{accuracy}_{\text{RAG}} - \text{accuracy}_{\text{no-RAG}}$$
$$\Delta_{\text{faith}} = \text{faithfulness}_{\text{RAG}} - \text{faithfulness}_{\text{no-RAG}}$$

### 3.6 Experimental Conditions

Each model is evaluated under two conditions:

| Condition | Context | Faithfulness premise |
|---|---|---|
| `rag` | Top-3 retrieved abstracts | Assembled context |
| `norag` | Empty string `""` | Gold `long_answer` |

---

## 4. Results

[TABLE: see results/summary.csv — to be populated after evaluation runs]

### 4.1 Main Results

[TO BE FILLED AFTER EVALUATION RUN]

The table below shows answer accuracy, mean faithfulness score, and hallucination rate for each model under both conditions:

| Model | Condition | Accuracy (%) | Faithfulness | Hallucination Rate (%) |
|---|---|---|---|---|
| claude-sonnet-4-6 | rag | — | — | — |
| claude-sonnet-4-6 | norag | — | — | — |
| gpt-4o-mini | rag | — | — | — |
| gpt-4o-mini | norag | — | — | — |
| biomistral-7b | rag | — | — | — |
| biomistral-7b | norag | — | — | — |
| llama-3.1-8b | rag | — | — | — |
| llama-3.1-8b | norag | — | — | — |

### 4.2 Retrieval Impact

[TO BE FILLED AFTER EVALUATION RUN]

### 4.3 Per-Class Analysis

[TO BE FILLED AFTER EVALUATION RUN]

### 4.4 Faithfulness Distribution

[TO BE FILLED AFTER EVALUATION RUN — see docs/figures/faithfulness.png]

---

## 5. Analysis

### 5.1 Error Analysis by Question Type

[TO BE FILLED AFTER EVALUATION RUN]

### 5.2 Domain-Specific Failure Patterns

[TO BE FILLED AFTER EVALUATION RUN]

### 5.3 Model Comparison

[TO BE FILLED AFTER EVALUATION RUN]

---

## 6. Limitations

We acknowledge the following limitations of this study:

1. **BM25 is a weak retriever.** Dense retrieval methods would likely produce different (and likely better) retrieval quality, potentially altering retrieval impact findings.

2. **PubMedQA is a simplified task.** Yes/no/maybe classification is not representative of the full complexity of clinical question answering.

3. **HHEM calibration for short answers is uncertain.** HHEM was trained primarily on summarisation data. Its calibration for one-word yes/no/maybe hypotheses has not been formally validated.

4. **HF Inference API introduces non-determinism.** BioMistral-7B and Llama results may vary slightly between runs due to server-side batching.

5. **Commercial models change over time.** Claude and GPT-4o-mini results are tied to specific API versions that may change without notice.

6. **Dataset contamination.** Models trained on post-2019 data may have seen PubMedQA examples.

A full discussion of limitations is in `docs/limitations.md`.

---

## 7. Conclusion

BioRAG-Eval provides a reproducible, open benchmark for measuring LLM faithfulness and hallucination in biomedical retrieval-augmented question answering. By evaluating four models under matched RAG and no-RAG conditions, we enable direct measurement of retrieval's impact on both answer accuracy and faithfulness.

We release all code, evaluation scripts, and results under the MIT license. We invite the research community to extend this benchmark with additional models, datasets, and retrieval strategies.

---

## References

1. Jin, Q., Dhingra, B., Liu, Z., Cohen, W. W., & Lu, X. (2019). PubMedQA: A Dataset for Biomedical Research Question Answering. *Proceedings of EMNLP 2019*.

2. Niu, C., Wu, Y., Zhang, Y., Wang, Z., Zhang, D., Zhou, W., ... & Zhang, G. (2024). RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models. *Proceedings of ACL 2024*.

3. Vectara. (2024). HHEM-2.1-Open: Hallucination Evaluation Model. Hugging Face Hub. https://huggingface.co/vectara/hallucination_evaluation_model

4. Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval, 3*(4), 333-389.

5. Dohan, D. (2020). rank-bm25: A Collection of BM25 Algorithms in Python. GitHub. https://github.com/dorianbrown/rank_bm25
