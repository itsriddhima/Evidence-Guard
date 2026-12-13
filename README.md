# EvidenceGuard
### Detecting Hallucinations in Retrieval-Augmented Generation Systems: A Comparative Study

An empirical study comparing pretrained similarity-based and Natural Language Inference (NLI)-based approaches for detecting hallucinations in LLM-generated responses against retrieved evidence.

**Tech Stack:** Python · Google Colab · Hugging Face Transformers · Sentence Transformers · Scikit-learn

---

### Key Contributions
- Implemented a hallucination detection pipeline using pretrained language models without fine-tuning.
- Benchmarked **MiniLM** and **DeBERTa-v3-small NLI** using the RAGTruth dataset.
- Applied source-grouped data splitting to reduce data leakage across evaluation sets.
- Evaluated model performance using F1, Precision, Recall, ROC-AUC and PR-AUC.
- Analysed inference latency and precision-recall trade-offs under CPU constraints.

### How It Works
1. **Data Preparation:** Merged RAGTruth responses with corresponding source evidence and converted annotated hallucination spans into binary response-level labels.
2. **MiniLM Baseline:** Generated sentence embeddings and calculated cosine similarity between responses and source evidence. Hallucination risk = `1 − cosine similarity`.
3. **DeBERTa NLI:** Evaluated source-response pairs using entailment probabilities. Hallucination risk = `1 − entailment probability`.
4. **Evaluation:** Compared both approaches on an identical 250-sample test subset using classification metrics and CPU inference time.

### Experimental Results

**Dataset:** RAGTruth | **Test Samples:** 250 | **Environment:** Google Colab (CPU)

| Metric | MiniLM | DeBERTa-v3-small |
|---|---:|---:|
| ROC-AUC | 0.5982 | 0.5994 |
| PR-AUC | 0.3015 | **0.3600** |
| Best F1 | **0.4286** | 0.4115 |
| Precision | 0.3020 | 0.2747 |
| Recall | 0.7377 | **0.8197** |
| Inference Time | **138.15s** | 395.13s |

### Key Findings
- MiniLM achieved a slightly higher F1 score and approximately **2.86× faster inference**.
- DeBERTa-v3-small achieved higher recall and PR-AUC.
- Both approaches showed limited discrimination, highlighting the challenges of reliable hallucination detection using pretrained models alone.

### Limitations & Future Work
- Evaluation was limited to a 250-sample CPU benchmark.
- Models were evaluated without fine-tuning on RAGTruth.
- Vectara HHEM was investigated but excluded from the final comparison due to a tokenizer conversion error in Google Colab.
- Future work includes larger-scale evaluation, GPU benchmarking, span-level analysis and additional benchmark datasets.

### Repository Structure

```text
Evidence-Guard/
│
├── README.md
├── evidenceguard_eval.ipynb
├── docs/
│   └── research-paper.pdf
└── outputs/
```

### Research Paper

**Title:** Detecting Hallucinations in Retrieval-Augmented Generation Systems: A Comparative Study

[Read the Research Paper (PDF)](docs/research-paper.pdf)

**Dataset:** [RAGTruth](https://arxiv.org/abs/2401.00396)

---

**Research Areas:** Natural Language Processing · Retrieval-Augmented Generation · Hallucination Detection · Model Benchmarking
