# Week 2 — Classical NLP & Embedding-Based Models

**Dialogue Summarization on SAMSum Dataset**  
*Internship Project — Week 2 of 6*

---

## Objective

Apply classical machine learning and embedding-based approaches to dialogue summarization by reframing the SAMSum task as **extractive sentence classification**:

- Each dialogue sentence is labelled **selected (1)** or **not selected (0)** based on ROUGE-L overlap (≥ 0.30) with the gold summary.
- Train TF-IDF and embedding-based classifiers (Logistic Regression, SVM, Naive Bayes, Random Forest).
- Compare with Week 1 extractive baselines.

---

## Quick Start

### 1. Install Requirements

```bash
cd Week2_Submission
pip install -r requirements.txt
```

### 2. Run All Experiments

```bash
python run_week2.py --experiment all
```

### 3. Run Individual Experiments

```bash
python run_week2.py --experiment tfidf        # TF-IDF + Classical ML only
python run_week2.py --experiment embeddings   # Word2Vec + SBERT only
python run_week2.py --experiment comparison   # Comparison plots only
```

### 4. Notebooks

Open the notebooks in Jupyter for interactive exploration:

```bash
cd notebooks
jupyter notebook
```

- `04_tfidf_classical_ml.ipynb` — TF-IDF feature extraction + LR/SVM/NB/RF
- `05_word_embeddings.ipynb` — Word2Vec + Sentence-BERT embeddings
- `06_model_comparison.ipynb` — Unified comparison of all models

---

## Experiments

### Experiment 1 — TF-IDF + Classical ML

| Config | Details |
|--------|---------|
| N-gram range | (1, 3) — unigrams, bigrams, trigrams |
| Analyzer | Word-level + char-level comparison |
| Max features | 5000, 10000, 20000 |
| Models | Logistic Regression, Linear SVM, Naive Bayes, Random Forest |
| Tuning | GridSearchCV (C ∈ {0.1, 1.0, 10.0}, 3-fold CV) |
| Class balance | `class_weight='balanced'` |

### Experiment 2 — Embedding-Based Models

| Method | Details |
|--------|---------|
| Word2Vec | Trained on SAMSum (sg=1, dim=100, window=5, min_count=2) |
| Sentence-BERT | `all-MiniLM-L6-v2` — 384-dim embeddings (inference only) |
| Classifiers | LR + SVM with GridSearchCV |

### Experiment 3 — Model Comparison

Unified comparison table and visualisations across all Week 1 + Week 2 models.

---

## Results Summary

| Model | Approach | Accuracy | Precision | Recall | F1 (Macro) | Train Time |
|-------|----------|:--------:|:---------:|:------:|:----------:|:----------:|
| **TF-IDF(char,10K) + RF** | Classical ML | **0.8890** | **0.5847** | **0.6642** | **0.6057** | 1082.24s |
| TF-IDF(word,20K) + LR | Classical ML | 0.8586 | 0.5685 | 0.6717 | 0.5843 | 8.04s |
| TF-IDF(word,20K) + SVM | Classical ML | 0.8521 | 0.5658 | 0.6722 | 0.5799 | 15.95s |
| TF-IDF(word,10K) + LR | Classical ML | 0.8282 | 0.5660 | 0.7041 | 0.5753 | 6.25s |
| TF-IDF(word,10K) + SVM | Classical ML | 0.8246 | 0.5644 | 0.7023 | 0.5723 | 14.98s |
| Word2Vec + LR | Embeddings | 0.6800 | 0.5395 | 0.6870 | 0.4896 | 18.94s |
| Word2Vec + SVM | Embeddings | 0.6762 | 0.5400 | 0.6907 | 0.4885 | 8.98s |
| SBERT + LR | Sentence Emb | 0.7518 | 0.5539 | 0.7229 | 0.5348 | 23.56s |
| SBERT + SVM | Sentence Emb | 0.7486 | 0.5543 | 0.7269 | 0.5340 | 23.84s |

*Showing top models. Full results (20 configs) in `results/metrics/week2_results.csv`*

---

## File Structure

```
Week2_Submission/
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── run_week2.py                        # CLI entry point
├── notebooks/
│   ├── 04_tfidf_classical_ml.ipynb     # Experiment 1
│   ├── 05_word_embeddings.ipynb        # Experiment 2
│   └── 06_model_comparison.ipynb       # Experiment 3
├── src/
│   ├── __init__.py
│   ├── tfidf_models.py                 # TFIDFPipeline class
│   ├── embedding_models.py             # EmbeddingPipeline class
│   ├── classical_ml.py                 # ClassicalMLExperiment orchestrator
│   ├── week2_metrics.py                # Classification metrics
│   └── week2_visualization.py          # Plotting utilities
├── results/
│   ├── metrics/
│   │   ├── week2_results.csv           # All model metrics
│   │   └── error_analysis.csv          # Misclassified examples
│   ├── plots/
│   │   ├── confusion_matrix_lr.png
│   │   ├── confusion_matrix_svm.png
│   │   ├── tfidf_feature_importance.png
│   │   ├── embedding_comparison.png
│   │   ├── model_comparison_bar.png
│   │   └── error_analysis.png
│   └── experiment_logs/
│       └── week2_run.log
└── report/
    └── week2_report.md                 # Detailed report
```

---

## Key Design Decisions

1. **Extractive Reframing**: SAMSum is seq2seq, but classical ML needs fixed labels. We label sentences by ROUGE-L overlap with the gold summary (threshold=0.30). This creates a valid binary classification task.

2. **Class Imbalance**: Most dialogue sentences are *not* in the summary. We use `class_weight='balanced'` in all sklearn models to compensate.

3. **SBERT as Embedding-Only**: Sentence-BERT (`all-MiniLM-L6-v2`) is used strictly for encoding — no fine-tuning. Transformer fine-tuning is reserved for Week 3.

4. **Reproducibility**: `random_state=42` everywhere. All results logged to `experiment_logs/week2_run.log`.

---

## Dependencies

See `requirements.txt`. Key packages:
- `scikit-learn >= 1.3` — classifiers, metrics, GridSearchCV
- `gensim >= 4.3` — Word2Vec training
- `sentence-transformers >= 2.2` — SBERT encoding
- `rouge-score` — ROUGE-L for extractive labelling
- `matplotlib`, `seaborn` — visualisation
