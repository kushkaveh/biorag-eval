# BioRAG-Eval — Known Limitations

This document describes the known limitations of BioRAG-Eval. Researchers citing or building on this work should be aware of all of these.

---

## 1. BM25 Is a Weak Retriever

BM25 is a classic sparse retrieval method based on term frequency. It has well-documented weaknesses:

- **Vocabulary mismatch:** BM25 cannot handle synonyms or paraphrases. A question about "myocardial infarction" may not retrieve the most relevant abstract about "heart attack" if the two terms don't co-occur.
- **No semantic understanding:** BM25 ignores word meaning and sentence structure. Dense retrieval methods (e.g., MedCPT, BioLinkBERT, ColBERT) would likely produce meaningfully different retrieval quality and could alter our retrieval impact findings.
- **Small corpus:** The retrieval corpus consists of only 500 training-split abstracts. In a realistic biomedical RAG system, the corpus would contain millions of PubMed abstracts.

**Implication:** Our BM25 retrieval results are a lower bound on what a well-engineered RAG system could achieve. Negative retrieval impact deltas may reflect BM25's limitations as much as the models' behaviour.

---

## 2. PubMedQA Is a Simple QA Task

PubMedQA constrains answers to yes/no/maybe, which simplifies evaluation but limits generalisability:

- Real clinical questions rarely have yes/no/maybe answers. They involve dosing, differential diagnosis, treatment sequencing, risk quantification, and patient-specific factors.
- The "maybe" class is notoriously underrepresented and harder to predict, making accuracy metrics on this class less reliable.
- PubMedQA abstracts were written to support their yes/no/maybe conclusions. The retrieval task is partly circular — the gold answer is derivable from the abstract, which is also in the retrieval corpus.

---

## 3. HHEM Calibration Is Imperfect for This Task

HHEM-2.1-Open was primarily fine-tuned on summarisation faithfulness data (CNN/DailyMail, XSum, etc.). Its calibration for short yes/no/maybe answers in a biomedical QA setting has not been validated at scale. Specific concerns:

- A model answering "Yes" when the context says "Yes, but with caveats" may receive a high faithfulness score even though it omitted important nuance.
- One-word answers ("Yes", "No") lack the textual content that HHEM was designed to evaluate. HHEM scores for single-word hypotheses should be interpreted with caution.
- We do not perform large-scale human annotation to validate HHEM calibration on this task. Any reported faithfulness scores are HHEM estimates, not ground-truth faithfulness measures.

---

## 4. HF Inference API vs Local Model Execution

BioMistral-7B and Llama-3.1-8B are evaluated via the Hugging Face Inference API rather than locally. This introduces:

- **Version ambiguity:** The Inference API may serve a different quantisation, GGUF variant, or revision than the canonical HuggingFace Hub checkpoint.
- **Non-determinism:** Even with `temperature=0.01`, the Inference API may produce different outputs across runs due to server-side batching or quantisation.
- **Rate limiting:** API rate limits may force early termination of runs, producing incomplete results.

For full reproducibility, models should ideally be run locally with pinned weights.

---

## 5. Commercial Model Versions Change Over Time

Claude and GPT-4o-mini are accessed via versioned APIs, but the underlying model weights may be updated by the providers:

- Results from `claude-sonnet-4-6` may differ after an Anthropic model update even if the model string remains the same.
- We do not pin model versions at the checkpoint level (this is not possible with closed API models).

Researchers replicating our results should note the date of evaluation in addition to the model version string.

---

## 6. This Is a Research Benchmark, Not Clinical Validation

All results in BioRAG-Eval are research measurements. This is not a clinical validation study:

- No human clinical experts were involved in designing the evaluation criteria.
- No patient outcomes data is used.
- None of the models evaluated here have been tested for clinical safety, efficacy, or regulatory compliance.

**BioRAG-Eval results must not be used to justify deployment of any model in a clinical setting.**

---

## 7. Dataset Contamination Risk

The PubMedQA dataset was published in 2019. Models trained on data scraped after 2019 may have seen PubMedQA examples in their training data. We do not perform contamination checks on any of the evaluated models. Accuracy metrics may be inflated for models with training cutoffs after PubMedQA's release.

---

## 8. Single Dataset Evaluation

MVP results cover only PubMedQA. Conclusions about "biomedical RAG faithfulness" based solely on PubMedQA may not generalise to:

- Multi-hop biomedical questions (HotpotQA-style)
- Clinical notes comprehension
- Drug interaction reasoning
- Radiology report interpretation
- USMLE-style multiple-choice questions (covered in Phase 2 with MedQA)

Phase 2 of this project adds MedQA to address this gap partially.
