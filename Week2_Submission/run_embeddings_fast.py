#!/usr/bin/env python
"""
run_embeddings_fast.py
======================
Fast embedding experiment runner — subsamples training data for speed.
Uses stratified sampling to keep class ratios intact.

Usage:  python run_embeddings_fast.py
"""

import os
import sys
import time
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.utils import resample

# Paths
WEEK2_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(WEEK2_ROOT))
PROJECT_ROOT = WEEK2_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(1, str(PROJECT_ROOT))

from src.classical_ml import (
    load_samsum_split, _prepare_sentence_data,
    RESULTS_DIR, METRICS_DIR, PLOTS_DIR, LOGS_DIR,
)
from src.embedding_models import EmbeddingPipeline
from src.week2_metrics import compute_metrics_with_time, format_metrics_table
from src.week2_visualization import (
    plot_confusion_matrix, plot_embedding_comparison,
    plot_model_comparison, plot_training_time, plot_side_by_side_cm,
)

RANDOM_SEED = 42
MAX_TRAIN_SENTENCES = 15000   # subsample for speed
MAX_TEST_SENTENCES = 5000


def setup_logging():
    os.makedirs(str(LOGS_DIR), exist_ok=True)
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOGS_DIR / "week2_run.log"), mode="a", encoding="utf-8"),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
    return logging.getLogger("week2_emb")


def stratified_subsample(sentences, labels, dial_ids, max_n, seed=42):
    """Stratified subsample preserving class ratios."""
    arr_s = np.array(sentences)
    arr_l = np.array(labels)
    arr_d = np.array(dial_ids)
    
    if len(arr_s) <= max_n:
        return list(arr_s), list(arr_l), list(arr_d)
    
    np.random.seed(seed)
    
    # Separate by class
    pos_idx = np.where(arr_l == 1)[0]
    neg_idx = np.where(arr_l == 0)[0]
    
    pos_ratio = len(pos_idx) / len(arr_l)
    n_pos = max(int(max_n * pos_ratio), min(100, len(pos_idx)))
    n_neg = max_n - n_pos
    
    sel_pos = np.random.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False)
    sel_neg = np.random.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
    
    sel = np.sort(np.concatenate([sel_pos, sel_neg]))
    return list(arr_s[sel]), list(arr_l[sel]), list(arr_d[sel])


def main():
    logger = setup_logging()
    os.makedirs(str(PLOTS_DIR), exist_ok=True)
    os.makedirs(str(METRICS_DIR), exist_ok=True)

    logger.info("=" * 60)
    logger.info("EMBEDDING EXPERIMENTS (FAST MODE)")
    logger.info("=" * 60)

    # Load data
    logger.info("Loading SAMSum data ...")
    train_df = load_samsum_split("train")
    test_df = load_samsum_split("test")

    logger.info("Creating extractive sentence labels ...")
    train_sents, train_labels, train_ids = _prepare_sentence_data(train_df, rouge_threshold=0.30)
    test_sents, test_labels, test_ids = _prepare_sentence_data(test_df, rouge_threshold=0.30)

    logger.info("Full data: train=%d, test=%d", len(train_sents), len(test_sents))

    # Subsample for speed
    train_sents, train_labels, train_ids = stratified_subsample(
        train_sents, train_labels, train_ids, MAX_TRAIN_SENTENCES
    )
    test_sents, test_labels, test_ids = stratified_subsample(
        test_sents, test_labels, test_ids, MAX_TEST_SENTENCES
    )
    logger.info("Subsampled: train=%d (pos=%d), test=%d (pos=%d)",
                len(train_sents), sum(train_labels),
                len(test_sents), sum(test_labels))

    all_results = {}
    confusion_matrices = {}

    # ========== Word2Vec ==========
    try:
        logger.info("--- Word2Vec ---")
        tokenized = [s.lower().split() for s in train_sents]
        
        w2v_pipe = EmbeddingPipeline("word2vec", embedding_dim=100)
        w2v_pipe.build_embeddings(tokenized)
        logger.info("Word2Vec vocab: %d", len(w2v_pipe._model.wv))

        X_train_w2v = w2v_pipe.encode(train_sents)
        X_test_w2v = w2v_pipe.encode(test_sents)
        logger.info("W2V encoded: train=%s, test=%s", X_train_w2v.shape, X_test_w2v.shape)

        for clf in ["logistic_regression", "svm"]:
            label = f"Word2Vec+{clf}"
            logger.info("Training %s ...", label)
            info = w2v_pipe.fit_classifier(X_train_w2v, train_labels, model_name=clf)
            metrics = w2v_pipe.evaluate(X_test_w2v, test_labels)
            metrics["best_params"] = info["best_params"]
            all_results[label] = metrics
            confusion_matrices[label] = metrics["confusion_matrix"]
            logger.info("  %s — F1 macro: %.4f (params: %s)",
                        label, metrics["f1_macro"], info["best_params"])
    except Exception as e:
        logger.error("Word2Vec FAILED: %s", e, exc_info=True)

    # ========== Sentence-BERT ==========
    try:
        logger.info("--- Sentence-BERT ---")
        sbert_pipe = EmbeddingPipeline("sbert")
        sbert_pipe.build_embeddings([])
        logger.info("SBERT model loaded.")

        logger.info("Encoding train sentences (%d) ...", len(train_sents))
        X_train_sbert = sbert_pipe.encode(train_sents)
        logger.info("Encoding test sentences (%d) ...", len(test_sents))
        X_test_sbert = sbert_pipe.encode(test_sents)
        logger.info("SBERT encoded: train=%s, test=%s", X_train_sbert.shape, X_test_sbert.shape)

        for clf in ["logistic_regression", "svm"]:
            label = f"SBERT+{clf}"
            logger.info("Training %s ...", label)
            info = sbert_pipe.fit_classifier(X_train_sbert, train_labels, model_name=clf)
            metrics = sbert_pipe.evaluate(X_test_sbert, test_labels)
            metrics["best_params"] = info["best_params"]
            all_results[label] = metrics
            confusion_matrices[label] = metrics["confusion_matrix"]
            logger.info("  %s — F1 macro: %.4f (params: %s)",
                        label, metrics["f1_macro"], info["best_params"])
    except Exception as e:
        logger.error("SBERT FAILED: %s", e, exc_info=True)

    # ========== Plots ==========
    logger.info("Generating plots ...")

    # Embedding comparison bar
    emb_rows = []
    for name, m in all_results.items():
        if "f1_macro" in m:
            emb_rows.append({"Model": name, "F1_Macro": m["f1_macro"], "Accuracy": m["accuracy"]})
    if emb_rows:
        plot_embedding_comparison(
            pd.DataFrame(emb_rows),
            save_path=str(PLOTS_DIR / "embedding_comparison.png"),
        )

    # ========== Merge with existing TF-IDF results ==========
    existing_csv = METRICS_DIR / "week2_results.csv"
    if existing_csv.exists():
        tfidf_df = pd.read_csv(existing_csv)
        logger.info("Loaded existing TF-IDF results: %d models", len(tfidf_df))
    else:
        tfidf_df = pd.DataFrame()

    # Build embedding rows
    new_rows = []
    for name, m in all_results.items():
        if "f1_macro" not in m:
            continue
        approach = "Embeddings" if "Word2Vec" in name else "Sentence Emb"
        new_rows.append({
            "Model": name,
            "Approach": approach,
            "Accuracy": round(m["accuracy"], 4),
            "Precision_Macro": round(m["precision_macro"], 4),
            "Recall_Macro": round(m["recall_macro"], 4),
            "F1_Macro": round(m["f1_macro"], 4),
            "F1_Weighted": round(m["f1_weighted"], 4),
            "Train_Time_s": round(m.get("train_time_s", 0.0), 2),
        })
    emb_df = pd.DataFrame(new_rows)

    # Combine
    combined = pd.concat([tfidf_df, emb_df], ignore_index=True)
    combined.to_csv(str(METRICS_DIR / "week2_results.csv"), index=False)
    logger.info("Combined results saved (%d models total)", len(combined))

    # Model comparison plot (all models)
    if len(combined) > 0:
        top8 = combined.nlargest(8, "F1_Macro")
        plot_model_comparison(
            top8,
            metric_cols=["Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro"],
            title="Week 2 — Top Models by F1 Macro",
            save_path=str(PLOTS_DIR / "model_comparison_bar.png"),
        )
        plot_training_time(
            top8,
            save_path=str(PLOTS_DIR / "training_time.png"),
        )

    # Print final table
    print("\n" + "=" * 80)
    print("FINAL WEEK 2 RESULTS")
    print("=" * 80)
    print(combined.to_string(index=False))

    logger.info("✅ Embedding experiments complete!")


if __name__ == "__main__":
    main()
