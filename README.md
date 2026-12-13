# EvidenceGuard
### Detecting Hallucinations in Retrieval-Augmented Generation Systems: A Comparative Study

**An empirical evaluation of similarity-based and Natural Language Inference (NLI)-based approaches for detecting hallucinations in LLM-generated responses.**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-yellow)
![Research](https://img.shields.io/badge/Type-Empirical%20Research-blue)
![Dataset](https://img.shields.io/badge/Dataset-RAGTruth-green)

---

## Overview

Large Language Models (LLMs) can generate factually incorrect or unsupported statements, even when operating within Retrieval-Augmented Generation (RAG) pipelines.

EvidenceGuard investigates how effectively pretrained models can identify hallucinations by evaluating generated claims against their corresponding evidence.

This research presents a comparative evaluation of two approaches:

1. **Similarity-based detection:** Uses MiniLM embeddings and cosine similarity to estimate semantic alignment between generated claims and retrieved evidence.
2. **NLI-based detection:** Uses DeBERTa-v3-small to evaluate the entailment relationship between claims and evidence.

The objective is to examine their detection performance, classification behaviour, and computational efficiency under a common evaluation setup.

## Research Objectives

- Develop a claim-verification pipeline for evaluating LLM-generated claims against retrieved evidence.
- Compare semantic similarity and Natural Language Inference approaches.
- Evaluate detection performance using standard classification and ranking metrics.
- Investigate precision-recall trade-offs and threshold sensitivity.
- Analyse computational cost and inference latency to understand practical deployment considerations.

## Methodology

The evaluation pipeline consists of the following stages:

1. **Claim and Evidence Input:** Obtain generated claims and their corresponding evidence.
2. **Semantic Similarity:** Generate embeddings using MiniLM and calculate cosine similarity.
3. **NLI Evaluation:** Evaluate claim-evidence relationships using DeBERTa-v3-small.
4. **Threshold-based Classification:** Convert model scores into verification predictions.
5. **Performance Evaluation:** Compare predictions against ground-truth annotations.

### Classification Categories

| Category | Meaning |
|---|---|
| Supported | Evidence supports the generated claim. |
| Contradicted | Evidence conflicts with the generated claim. |
| Unverifiable | Available evidence is insufficient to establish the claim. |

## Models Evaluated

| Model | Approach | Scoring Mechanism |
|---|---|---|
| MiniLM | Semantic similarity | 1 - Cosine Similarity |
| DeBERTa-v3-small | Natural Language Inference | 1 - Entailment Probability |

Both approaches were evaluated using the same 250-sample test set.

## Dataset

**Primary Dataset: RAGTruth**

RAGTruth is a benchmark dataset containing annotated hallucinations in Retrieval-Augmented Generation responses.

For the reported experiment, a 250-sample evaluation subset was used to compare the two detection approaches.

Dataset reference:

- [RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models](https://arxiv.org/abs/2401.00396)

## Experimental Results

The following results were obtained from the 250-sample evaluation.

| Metric | MiniLM | DeBERTa-v3-small |
|---|---:|---:|
| Test Samples | 250 | 250 |
| ROC-AUC | 0.5982 | 0.5994 |
| PR-AUC | 0.3015 | 0.3600 |
| Best F1 Score | **0.4286** | 0.4115 |
| Precision | 0.3020 | 0.2747 |
| Recall | 0.7377 | 0.8197 |
| Decision Threshold | 0.1935 | 0.9949 |
| Inference Time | **138.15 s** | 395.13 s |

### Key Findings

- **F1 Performance:** MiniLM achieved a marginally higher F1 score of 0.4286 compared with 0.4115 for DeBERTa-v3-small.
- **Recall:** DeBERTa-v3-small achieved higher recall (0.8197), indicating stronger detection of positive hallucination cases at its reported operating threshold.
- **Precision-Recall:** DeBERTa achieved a higher PR-AUC of 0.3600 compared with MiniLM's 0.3015.
- **Computational Efficiency:** MiniLM completed inference in 138.15 seconds, approximately 2.86× faster than DeBERTa-v3-small.

### Interpretation

The results highlight a trade-off between computational efficiency and detection behaviour.

MiniLM offers lower inference latency and slightly higher F1 performance, while DeBERTa-v3-small achieves higher recall and PR-AUC.

However, the relatively modest ROC-AUC and F1 scores indicate that neither approach provides consistently reliable hallucination detection under the evaluated setup.

These findings motivate further investigation into evidence quality, threshold calibration, model selection, and more robust verification strategies.

## Evaluation Metrics

The study uses the following metrics:

- **Precision:** Proportion of predicted hallucinations that are actual hallucinations.
- **Recall:** Proportion of actual hallucinations successfully detected.
- **F1 Score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Measures discrimination across classification thresholds.
- **PR-AUC:** Measures precision-recall performance across thresholds.
- **Inference Time:** Measures computational time required for model evaluation.

## Technology Stack

- Python
- Hugging Face Transformers
- Sentence Transformers
- MiniLM
- DeBERTa-v3-small
- Natural Language Inference (NLI)
- Scikit-learn
- RAGTruth

