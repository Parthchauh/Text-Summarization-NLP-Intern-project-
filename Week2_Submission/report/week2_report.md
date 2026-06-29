# Week 2 Report — Classical NLP & Embedding-Based Models

**Project**: Dialogue Summarization on SAMSum Dataset  
**Week**: 2 of 6  
**Date**: June 2026  
**Author**: NLP Intern

---

## 1. Objective

Week 2 extends the Week 1 baseline (extractive rule-based models) by applying **classical machine learning** and **embedding-based approaches** to dialogue summarization. Since SAMSum is inherently a seq2seq (abstractive) task, we **reframe** it as a **binary sentence classification** problem:

> Given a dialogue sentence, predict whether it should be *selected* (1) or *not selected* (0) for the extractive summary, based on ROUGE-L overlap (≥ 0.30) with the gold summary.

This formulation allows us to apply standard classification metrics (accuracy, precision, recall, F1, confusion matrices) and compare a variety of feature representations.

---

## 2. Methodology

### 2.1 Extractive Label Creation

Each dialogue is split into individual sentences/turns by newline-delimited SAMSum format (with speaker-tag stripping). Every sentence is scored against the gold summary using ROUGE-L F-measure. Sentences with ROUGE-L ≥ 0.30 are labelled **selected (1)**; all others are labelled **not selected (0)**.

This yields a heavily imbalanced dataset (most dialogue turns are not summary-worthy), which we address via `class_weight='balanced'` across all sklearn classifiers.

### 2.2 Experiment 1 — TF-IDF + Classical ML

**Feature Extraction:**
- TF-IDF vectorizer with n-gram range (1, 3), sublinear TF, unicode accent stripping
- Word-level and character-level (`char_wb`) variants
- Max features: 5,000 / 10,000 / 20,000

**Classifiers (all with `class_weight='balanced'`, `random_state=42`):**
- **Logistic Regression** — C ∈ {0.1, 1.0, 10.0} via 3-fold GridSearchCV
- **Linear SVM** — C ∈ {0.1, 1.0, 10.0} via 3-fold GridSearchCV
- **Multinomial Naive Bayes** — α ∈ {0.1, 0.5, 1.0}
- **Random Forest** — n_estimators ∈ {50, 100}, max_depth ∈ {None, 20}

### 2.3 Experiment 2 — Embedding-Based Models

**Word2Vec (trained on SAMSum):**
- `gensim.models.Word2Vec(sg=1, vector_size=100, window=5, min_count=2, epochs=10)`
- Sentence representation: mean of word vectors (zero-vector fallback for OOV)
- Classifiers: LR, SVM with GridSearchCV + StandardScaler

**Sentence-BERT (inference only):**
- Model: `all-MiniLM-L6-v2` (384-dimensional dense vectors)
- Full sentence encoding with batch_size=128
- Classifiers: LR, SVM with GridSearchCV + StandardScaler

### 2.4 Experiment 3 — Model Comparison

Aggregated all Week 2 models into a unified comparison with grouped bar charts, training-time analysis, and side-by-side confusion matrices.

---

## 3. Results

### 3.1 Full Results Table

| Model | Approach | Accuracy | Precision (Macro) | Recall (Macro) | F1 (Macro) | Train Time (s) |
|-------|----------|:--------:|:------------------:|:--------------:|:----------:|:--------------:|
| TF-IDF(word, 5K) + LR | Classical ML | 0.7936 | 0.5656 | 0.7409 | 0.5643 | 12.70 |
| TF-IDF(word, 5K) + SVM | Classical ML | 0.7880 | 0.5637 | 0.7379 | 0.5599 | 9.99 |
| TF-IDF(word, 5K) + NB | Classical ML | 0.9501 | 0.7255 | 0.5092 | 0.5058 | 0.77 |
| TF-IDF(word, 5K) + RF | Classical ML | 0.8073 | 0.5530 | 0.6761 | 0.5528 | 652.92 |
| **TF-IDF(word, 10K) + LR** | Classical ML | **0.8282** | **0.5660** | **0.7041** | **0.5753** | 6.25 |
| TF-IDF(word, 10K) + SVM | Classical ML | 0.8246 | 0.5644 | 0.7023 | 0.5723 | 14.98 |
| TF-IDF(word, 10K) + NB | Classical ML | 0.9490 | 0.6827 | 0.5243 | 0.5334 | 0.90 |
| TF-IDF(word, 10K) + RF | Classical ML | 0.8009 | 0.5525 | 0.6793 | 0.5502 | 706.15 |
| **TF-IDF(word, 20K) + LR** | Classical ML | **0.8586** | **0.5685** | **0.6717** | **0.5843** | 8.04 |
| TF-IDF(word, 20K) + SVM | Classical ML | 0.8521 | 0.5658 | 0.6722 | 0.5799 | 15.95 |
| TF-IDF(word, 20K) + NB | Classical ML | 0.9490 | 0.6863 | 0.5269 | 0.5378 | 0.81 |
| TF-IDF(word, 20K) + RF | Classical ML | 0.8065 | 0.5554 | 0.6861 | 0.5556 | 785.49 |
| TF-IDF(char, 10K) + LR | Classical ML | 0.8004 | 0.5631 | 0.7235 | 0.5635 | 23.29 |
| TF-IDF(char, 10K) + SVM | Classical ML | 0.7974 | 0.5642 | 0.7311 | 0.5638 | 88.96 |
| TF-IDF(char, 10K) + NB | Classical ML | 0.9486 | 0.6307 | 0.5110 | 0.5098 | 2.14 |
| **TF-IDF(char, 10K) + RF** | Classical ML | **0.8890** | **0.5847** | **0.6642** | **0.6057** | 1082.24 |
| Word2Vec + LR | Embeddings | 0.6800 | 0.5395 | 0.6870 | 0.4896 | 18.94 |
| Word2Vec + SVM | Embeddings | 0.6762 | 0.5400 | 0.6907 | 0.4885 | 8.98 |
| SBERT + LR | Sentence Emb | 0.7518 | 0.5539 | 0.7229 | 0.5348 | 23.56 |
| SBERT + SVM | Sentence Emb | 0.7486 | 0.5543 | 0.7269 | 0.5340 | 23.84 |

### 3.2 Best Models Per Approach

| Rank | Model | F1 (Macro) | Accuracy |
|:----:|-------|:----------:|:--------:|
| 1 | **TF-IDF(char, 10K) + RF** | **0.6057** | 0.8890 |
| 2 | TF-IDF(word, 20K) + LR | 0.5843 | 0.8586 |
| 3 | TF-IDF(word, 20K) + SVM | 0.5799 | 0.8521 |
| 4 | TF-IDF(word, 10K) + LR | 0.5753 | 0.8282 |
| 5 | SBERT + LR | 0.5348 | 0.7518 |
| 6 | Word2Vec + LR | 0.4896 | 0.6800 |

---

## 4. Analysis & Discussion

### 4.1 TF-IDF Performance

- **Best overall model**: TF-IDF(char, 10K) + Random Forest achieves the highest F1 Macro (0.6057), though at significant computational cost (1082s training time).
- **Best speed/quality trade-off**: TF-IDF(word, 20K) + Logistic Regression (F1=0.5843) trains in just 8 seconds — an excellent practical choice.
- **Increasing max_features** from 5K → 10K → 20K consistently improves LR and SVM F1, suggesting the model benefits from a richer feature vocabulary.
- **Naive Bayes** achieves the highest raw accuracy (~95%) due to predicting the majority class ("Not Selected") very well, but its F1 Macro is low (~0.51) because it severely under-predicts the minority "Selected" class.
- **Character-level n-grams** do not improve over word-level for LR/SVM but perform well with Random Forest, likely capturing sub-word patterns that tree ensembles exploit.

### 4.2 Embedding Performance

- **SBERT (all-MiniLM-L6-v2)** outperforms Word2Vec by ~5 F1 points (0.534 vs 0.489), demonstrating the advantage of pre-trained contextual sentence embeddings.
- **Word2Vec** trained only on the SAMSum corpus (~14K dialogues) produces relatively weak 100-dim vectors due to limited vocabulary exposure.
- Both embedding methods underperform TF-IDF, which is expected since:
  - TF-IDF captures exact lexical overlap signals that are directly aligned with how ROUGE-L labels were created
  - Embeddings focus on semantic similarity, which is a harder (but more generalizable) proxy

### 4.3 Class Imbalance Handling

- The dataset is highly imbalanced (most sentences are "Not Selected")
- `class_weight='balanced'` effectively shifts decision boundaries to improve minority-class recall
- Models without class balancing (NB) achieve high accuracy but poor F1 Macro

### 4.4 Error Analysis

Misclassified examples (saved to `results/metrics/error_analysis.csv`) reveal key failure modes:

1. **Very short turns** (< 5 words): greetings, back-channels ("ok", "sure", "hi") are often incorrectly predicted as "Selected" because they share common words with many summaries
2. **Multi-topic dialogues**: relevant information is scattered across many turns, making it hard for sentence-level classifiers to identify the most important ones
3. **Informal language**: abbreviations, emojis, file attachments (e.g., `<file_gif>`, `<file_photo>`) reduce TF-IDF effectiveness
4. **Dialogue-context dependence**: Some sentences are summary-worthy only in context (e.g., "I'll be home soon" is informative after a "what time?" question), which single-sentence classifiers miss

---

## 5. Key Findings

1. **TF-IDF + Linear Models** are surprisingly competitive for sentence-level extraction from dialogue, with F1 Macro up to 0.5843 for LR.
2. **TF-IDF features are well-suited** for this ROUGE-labelled task because ROUGE itself is essentially a word-overlap metric — so lexical features naturally align with the labels.
3. **Sentence-BERT embeddings** capture semantic similarity better than bag-of-words, but still fall short of TF-IDF on this lexically-defined extraction task.
4. **Word2Vec** (trained on the small SAMSum corpus) underperforms SBERT due to limited training data and lack of contextual encoding.
5. **Character-level TF-IDF** does not improve over word-level for linear classifiers, but helps Random Forest via sub-word pattern capture.
6. **Class imbalance** is effectively addressed by `class_weight='balanced'` — without it, Naive Bayes achieves 95% accuracy but only 0.51 F1 Macro.
7. **GridSearchCV** consistently selects moderate regularisation (C=1.0) for both LR and SVM across all feature representations.
8. **Extractive reframing** has inherent limitations for SAMSum — gold summaries are abstractive and often paraphrase or merge multiple dialogue turns, making sentence-level extraction a noisy proxy.

---

## 6. Plots Generated

| Plot | File | Description |
|------|------|-------------|
| Confusion Matrix — LR | `confusion_matrix_lr.png` | TF-IDF(word, 10K) + LR predictions |
| Confusion Matrix — SVM | `confusion_matrix_svm.png` | TF-IDF(word, 10K) + SVM predictions |
| TF-IDF Feature Importance | `tfidf_feature_importance.png` | Top 20 features by coefficient magnitude |
| Embedding Comparison | `embedding_comparison.png` | F1 Macro across all embedding methods |
| Model Comparison Bar | `model_comparison_bar.png` | Grouped bar chart — top 8 models by F1 |
| Error Analysis | `error_analysis.png` | Misclassification rate by sentence length |
| Training Time | `training_time.png` | Training time comparison across models |

All plots are saved at 150 DPI in `results/plots/`.

---

## 7. Reproducibility

- `random_state=42` used throughout all experiments
- Full run log: `results/experiment_logs/week2_run.log`
- All results: `results/metrics/week2_results.csv`
- Error samples: `results/metrics/error_analysis.csv`

---

## 8. Next Steps (Week 3)

- Fine-tune transformer models (T5-small, BART-base) for **abstractive summarisation** (seq2seq)
- Compare transformer ROUGE scores with Week 1 baselines and Week 2 extractive results
- Implement beam search decoding vs. nucleus sampling and evaluate generation quality
- Track training/validation loss curves using TensorBoard or W&B
