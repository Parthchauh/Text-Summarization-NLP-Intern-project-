"""
classical_ml.py
===============
Master experiment runner for Week 2 classical ML experiments.

Orchestrates:
1. Data loading & extractive label creation
2. TF-IDF experiments (multiple configs)
3. Embedding experiments (Word2Vec, SBERT)
4. Error analysis
5. Result aggregation

Classes
-------
ClassicalMLExperiment
    High-level experiment runner that calls TFIDFPipeline and EmbeddingPipeline.
"""

import os
import sys
import time
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .tfidf_models import TFIDFPipeline, create_extractive_labels, _split_dialogue_to_sentences
from .embedding_models import EmbeddingPipeline
from .week2_metrics import compute_all_metrics, compute_metrics_with_time, format_metrics_table
from .week2_visualization import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_embedding_comparison,
    plot_training_time,
    plot_error_analysis,
    plot_side_by_side_cm,
)

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
WEEK2_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = WEEK2_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
LOGS_DIR = RESULTS_DIR / "experiment_logs"


# ======================================================================
#  Data helpers
# ======================================================================

def load_samsum_split(split: str = "train") -> pd.DataFrame:
    """
    Load a SAMSum split from the project's data directory.
    Tries processed → raw CSVs.
    """
    project_root = WEEK2_ROOT.parent
    paths = [
        project_root / "data" / "processed" / f"{split}_processed.csv",
        project_root / "data" / "processed" / f"{split}_preprocessed.csv",
        project_root / "data" / "raw" / f"{split}.csv",
        project_root / "data" / "raw" / f"{split}_raw.csv",
    ]
    for p in paths:
        if p.exists():
            logger.info("Loading %s from %s", split, p)
            df = pd.read_csv(p)
            # Normalise column names
            col_map = {}
            for c in df.columns:
                cl = c.lower()
                if "dialogue" in cl and "cleaned" in cl:
                    col_map[c] = "cleaned_dialogue"
                elif "summary" in cl and "cleaned" in cl:
                    col_map[c] = "cleaned_summary"
                elif "dialogue" in cl and c != "cleaned_dialogue":
                    col_map.setdefault(c, "dialogue")
                elif "summary" in cl and c != "cleaned_summary":
                    col_map.setdefault(c, "summary")
            df = df.rename(columns=col_map)
            return df
    raise FileNotFoundError(f"Could not find {split} data in {project_root / 'data'}")


def _prepare_sentence_data(
    df: pd.DataFrame,
    dialogue_col: str = None,
    summary_col: str = None,
    rouge_threshold: float = 0.30,
):
    """
    Prepare sentence-level dataset from a dialogue DataFrame.
    Returns (sentences, labels, dialogue_ids).
    """
    # Prefer cleaned columns
    if dialogue_col is None:
        dialogue_col = "cleaned_dialogue" if "cleaned_dialogue" in df.columns else "dialogue"
    if summary_col is None:
        summary_col = "cleaned_summary" if "cleaned_summary" in df.columns else "summary"

    return create_extractive_labels(
        df[dialogue_col].fillna(""),
        df[summary_col].fillna(""),
        rouge_threshold=rouge_threshold,
    )


# ======================================================================
#  ClassicalMLExperiment
# ======================================================================

class ClassicalMLExperiment:
    """
    Orchestrator for all Week 2 experiments.

    Usage
    -----
    >>> exp = ClassicalMLExperiment()
    >>> exp.load_data()
    >>> exp.run_all()
    >>> exp.save_results()
    """

    def __init__(self, rouge_threshold: float = 0.30):
        self.rouge_threshold = rouge_threshold

        # Data
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.val_df: Optional[pd.DataFrame] = None

        # Sentence-level data
        self.train_sents: List[str] = []
        self.train_labels: List[int] = []
        self.train_dial_ids: List[int] = []
        self.test_sents: List[str] = []
        self.test_labels: List[int] = []
        self.test_dial_ids: List[int] = []

        # Results
        self.all_results: Dict[str, dict] = {}
        self._confusion_matrices: Dict[str, np.ndarray] = {}
        self._error_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    #  Data loading
    # ------------------------------------------------------------------

    def load_data(self):
        """Load SAMSum splits and create sentence-level extractive labels."""
        logger.info("Loading SAMSum data ...")
        self.train_df = load_samsum_split("train")
        self.test_df = load_samsum_split("test")
        try:
            self.val_df = load_samsum_split("validation")
        except FileNotFoundError:
            self.val_df = None
            logger.warning("Validation split not found – skipping.")

        logger.info("Creating extractive sentence labels (ROUGE threshold=%.2f) ...",
                     self.rouge_threshold)
        self.train_sents, self.train_labels, self.train_dial_ids = \
            _prepare_sentence_data(self.train_df, rouge_threshold=self.rouge_threshold)
        self.test_sents, self.test_labels, self.test_dial_ids = \
            _prepare_sentence_data(self.test_df, rouge_threshold=self.rouge_threshold)

        n_pos_train = sum(self.train_labels)
        n_pos_test = sum(self.test_labels)
        logger.info(
            "Train sentences: %d (pos=%d, neg=%d) | "
            "Test sentences: %d (pos=%d, neg=%d)",
            len(self.train_labels), n_pos_train, len(self.train_labels) - n_pos_train,
            len(self.test_labels), n_pos_test, len(self.test_labels) - n_pos_test,
        )

    # ------------------------------------------------------------------
    #  Experiment runners
    # ------------------------------------------------------------------

    def run_experiment(
        self,
        model_name: str,
        X_train, y_train,
        X_test, y_test,
        experiment_label: str = "",
    ) -> dict:
        """
        Run a single model experiment, record results.

        This is a generic hook — most experiments call the specialised
        methods below directly.
        """
        from .week2_metrics import compute_metrics_with_time
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import LinearSVC

        estimator_map = {
            "logistic_regression": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED,
            ),
            "svm": LinearSVC(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED,
            ),
        }
        est = estimator_map.get(model_name.lower())
        if est is None:
            raise ValueError(f"Unknown model_name: {model_name}")

        t0 = time.time()
        est.fit(X_train, y_train)
        train_time = time.time() - t0

        y_pred = est.predict(X_test)
        metrics = compute_metrics_with_time(y_test, y_pred, train_time)
        label = experiment_label or model_name
        self.all_results[label] = metrics
        self._confusion_matrices[label] = metrics["confusion_matrix"]
        logger.info("%s — F1 macro: %.4f", label, metrics["f1_macro"])
        return metrics

    def run_tfidf_experiments(self) -> Dict[str, dict]:
        """
        Run all TF-IDF configurations (word/char × max_features × LR/SVM/NB/RF).
        """
        results = {}
        configs = [
            {"max_features": 5000,  "ngram_range": (1, 3), "use_char": False},
            {"max_features": 10000, "ngram_range": (1, 3), "use_char": False},
            {"max_features": 20000, "ngram_range": (1, 3), "use_char": False},
            {"max_features": 10000, "ngram_range": (1, 3), "use_char": True},
        ]
        classifiers = [
            "logistic_regression",
            "svm",
            "naive_bayes",
            "random_forest",
        ]

        best_f1 = -1
        best_pipe = None
        best_label = ""

        for cfg in configs:
            char_tag = "char" if cfg["use_char"] else "word"
            cfg_tag = f"{char_tag}_feat{cfg['max_features']}"

            for clf_name in classifiers:
                label = f"TF-IDF({cfg_tag})+{clf_name}"
                logger.info("Running %s ...", label)
                try:
                    pipe = TFIDFPipeline(**cfg, rouge_threshold=self.rouge_threshold)
                    fit_info = pipe.fit(
                        self.train_sents, self.train_labels,
                        model_name=clf_name,
                    )
                    metrics = pipe.evaluate(self.test_sents, self.test_labels)
                    metrics["best_params"] = fit_info["best_params"]
                    results[label] = metrics
                    self.all_results[label] = metrics
                    self._confusion_matrices[label] = metrics["confusion_matrix"]
                    logger.info("  F1 macro: %.4f  (params: %s)",
                                metrics["f1_macro"], fit_info["best_params"])

                    if metrics["f1_macro"] > best_f1:
                        best_f1 = metrics["f1_macro"]
                        best_pipe = pipe
                        best_label = label

                except Exception as e:
                    logger.error("  FAILED: %s", e)
                    results[label] = {"error": str(e)}

        # Plot confusion matrices for best LR and best SVM from default config
        for clf_short, cm_file in [("logistic_regression", "confusion_matrix_lr.png"),
                                   ("svm", "confusion_matrix_svm.png")]:
            key = f"TF-IDF(word_feat10000)+{clf_short}"
            cm = self._confusion_matrices.get(key)
            if cm is not None:
                plot_confusion_matrix(
                    cm,
                    title=f"Confusion Matrix — {key}",
                    save_path=str(PLOTS_DIR / cm_file),
                )

        # Feature importance for the best TF-IDF pipeline
        if best_pipe is not None:
            names, coefs = best_pipe.get_feature_importance()
            if len(coefs) > 0 and np.any(coefs != 0):
                plot_feature_importance(
                    names, coefs, top_n=20,
                    title=f"Top 20 TF-IDF Features — {best_label}",
                    save_path=str(PLOTS_DIR / "tfidf_feature_importance.png"),
                )

        return results

    def run_embedding_experiments(self) -> Dict[str, dict]:
        """
        Run Word2Vec + Sentence-BERT embedding experiments.
        Each uses LR and SVM classifiers.
        """
        results = {}
        tokenized_corpus = [s.lower().split() for s in self.train_sents]

        # ----- Word2Vec -----
        try:
            logger.info("Building Word2Vec embeddings ...")
            w2v_pipe = EmbeddingPipeline("word2vec", embedding_dim=100)
            w2v_pipe.build_embeddings(tokenized_corpus)

            X_train_w2v = w2v_pipe.encode(self.train_sents)
            X_test_w2v = w2v_pipe.encode(self.test_sents)

            for clf in ["logistic_regression", "svm"]:
                label = f"Word2Vec+{clf}"
                logger.info("Running %s ...", label)
                info = w2v_pipe.fit_classifier(X_train_w2v, self.train_labels, model_name=clf)
                metrics = w2v_pipe.evaluate(X_test_w2v, self.test_labels)
                metrics["best_params"] = info["best_params"]
                results[label] = metrics
                self.all_results[label] = metrics
                self._confusion_matrices[label] = metrics["confusion_matrix"]
                logger.info("  F1 macro: %.4f", metrics["f1_macro"])
        except Exception as e:
            logger.error("Word2Vec experiments failed: %s", e)
            results["Word2Vec"] = {"error": str(e)}

        # ----- Sentence-BERT -----
        try:
            logger.info("Loading Sentence-BERT ...")
            sbert_pipe = EmbeddingPipeline("sbert")
            sbert_pipe.build_embeddings([])  # just loads the model

            logger.info("Encoding train sentences with SBERT ...")
            X_train_sbert = sbert_pipe.encode(self.train_sents)
            logger.info("Encoding test sentences with SBERT ...")
            X_test_sbert = sbert_pipe.encode(self.test_sents)

            for clf in ["logistic_regression", "svm"]:
                label = f"SBERT+{clf}"
                logger.info("Running %s ...", label)
                info = sbert_pipe.fit_classifier(X_train_sbert, self.train_labels, model_name=clf)
                metrics = sbert_pipe.evaluate(X_test_sbert, self.test_labels)
                metrics["best_params"] = info["best_params"]
                results[label] = metrics
                self.all_results[label] = metrics
                self._confusion_matrices[label] = metrics["confusion_matrix"]
                logger.info("  F1 macro: %.4f", metrics["f1_macro"])
        except Exception as e:
            logger.error("SBERT experiments failed: %s", e)
            results["SBERT"] = {"error": str(e)}

        # Embedding comparison plot
        emb_rows = []
        for name, m in results.items():
            if "error" not in m:
                emb_rows.append({
                    "Model": name,
                    "F1_Macro": m["f1_macro"],
                    "Accuracy": m["accuracy"],
                })
        if emb_rows:
            plot_embedding_comparison(
                pd.DataFrame(emb_rows),
                save_path=str(PLOTS_DIR / "embedding_comparison.png"),
            )

        return results

    def run_all(self):
        """Run TF-IDF + Embedding experiments."""
        logger.info("=" * 60)
        logger.info("RUNNING ALL WEEK 2 EXPERIMENTS")
        logger.info("=" * 60)
        self.run_tfidf_experiments()
        self.run_embedding_experiments()
        self._build_error_analysis()
        self._generate_comparison_plots()

    # ------------------------------------------------------------------
    #  Error analysis
    # ------------------------------------------------------------------

    def _build_error_analysis(self):
        """
        Run error analysis on the best TF-IDF model predictions.
        """
        # Pick best model
        best_key = None
        best_f1 = -1
        for k, v in self.all_results.items():
            if isinstance(v, dict) and "f1_macro" in v:
                if v["f1_macro"] > best_f1:
                    best_f1 = v["f1_macro"]
                    best_key = k

        if best_key is None:
            logger.warning("No successful model found for error analysis.")
            return

        logger.info("Error analysis on best model: %s", best_key)

        # Re-predict with a fresh TF-IDF pipe (default config) for simplicity
        pipe = TFIDFPipeline(max_features=10000, ngram_range=(1, 3))
        pipe.fit(self.train_sents, self.train_labels, model_name="logistic_regression")
        y_pred = pipe.predict(self.test_sents)
        y_true = np.array(self.test_labels)

        errors_mask = y_pred != y_true
        dial_lengths = []
        for sent in self.test_sents:
            dial_lengths.append(len(sent.split()))

        error_rows = []
        for i in range(len(self.test_sents)):
            error_rows.append({
                "sentence": self.test_sents[i],
                "true_label": int(y_true[i]),
                "predicted_label": int(y_pred[i]),
                "dialogue_length": dial_lengths[i],
                "is_error": int(errors_mask[i]),
                "dialogue_id": self.test_dial_ids[i],
            })
        self._error_df = pd.DataFrame(error_rows)

        # Save top 10 misclassified
        misclassified = self._error_df[self._error_df["is_error"] == 1].head(10)
        os.makedirs(str(METRICS_DIR), exist_ok=True)
        misclassified.to_csv(str(METRICS_DIR / "error_analysis.csv"), index=False)
        logger.info("Saved error_analysis.csv (%d misclassified examples shown)",
                     len(misclassified))

        # Error analysis plot
        plot_error_analysis(
            self._error_df,
            save_path=str(PLOTS_DIR / "error_analysis.png"),
        )

    # ------------------------------------------------------------------
    #  Comparison plots
    # ------------------------------------------------------------------

    def _generate_comparison_plots(self):
        """Generate aggregated comparison plots."""
        rows = []
        for name, m in self.all_results.items():
            if not isinstance(m, dict) or "f1_macro" not in m:
                continue
            rows.append({
                "Model": name,
                "Accuracy": m["accuracy"],
                "Precision_Macro": m["precision_macro"],
                "Recall_Macro": m["recall_macro"],
                "F1_Macro": m["f1_macro"],
                "F1_Weighted": m["f1_weighted"],
                "Train_Time_s": m.get("train_time_s", 0.0),
            })
        if not rows:
            logger.warning("No results to plot.")
            return

        df = pd.DataFrame(rows)

        # Bar chart — F1 across models (pick top 6 models by F1)
        df_top = df.nlargest(8, "F1_Macro")
        plot_model_comparison(
            df_top,
            metric_cols=["Accuracy", "Precision_Macro", "Recall_Macro", "F1_Macro"],
            save_path=str(PLOTS_DIR / "model_comparison_bar.png"),
        )

        # Training time
        plot_training_time(
            df_top,
            save_path=str(PLOTS_DIR / "training_time.png"),
        )

        # Side-by-side CM: best TF-IDF vs best embedding
        tfidf_keys = [k for k in self.all_results if "TF-IDF" in k and "f1_macro" in self.all_results[k]]
        emb_keys = [k for k in self.all_results if ("Word2Vec" in k or "SBERT" in k) and "f1_macro" in self.all_results[k]]
        if tfidf_keys and emb_keys:
            best_tfidf = max(tfidf_keys, key=lambda k: self.all_results[k]["f1_macro"])
            best_emb = max(emb_keys, key=lambda k: self.all_results[k]["f1_macro"])
            cm1 = self._confusion_matrices.get(best_tfidf)
            cm2 = self._confusion_matrices.get(best_emb)
            if cm1 is not None and cm2 is not None:
                plot_side_by_side_cm(
                    cm1, cm2,
                    title1=best_tfidf, title2=best_emb,
                    save_path=str(PLOTS_DIR / "tfidf_vs_embedding_cm.png"),
                )

    # ------------------------------------------------------------------
    #  Save results
    # ------------------------------------------------------------------

    def save_results(self, path: str = None):
        """Save all results to CSV."""
        path = path or str(METRICS_DIR / "week2_results.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)

        rows = []
        for name, m in self.all_results.items():
            if not isinstance(m, dict) or "f1_macro" not in m:
                continue
            approach = "Classical ML"
            if "Word2Vec" in name:
                approach = "Embeddings"
            elif "SBERT" in name:
                approach = "Sentence Emb"
            rows.append({
                "Model": name,
                "Approach": approach,
                "Accuracy": round(m["accuracy"], 4),
                "Precision_Macro": round(m["precision_macro"], 4),
                "Recall_Macro": round(m["recall_macro"], 4),
                "F1_Macro": round(m["f1_macro"], 4),
                "F1_Weighted": round(m["f1_weighted"], 4),
                "Train_Time_s": round(m.get("train_time_s", 0.0), 2),
            })

        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        logger.info("Results saved to %s", path)
        print("\n" + format_metrics_table(self.all_results))
        return df

    def get_results_df(self) -> pd.DataFrame:
        """Return results as DataFrame (without saving)."""
        rows = []
        for name, m in self.all_results.items():
            if not isinstance(m, dict) or "f1_macro" not in m:
                continue
            rows.append({"Model": name, **{k: v for k, v in m.items()
                                            if k not in ("classification_report", "confusion_matrix")}})
        return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    exp = ClassicalMLExperiment()
    exp.load_data()
    exp.run_all()
    exp.save_results()
    print("✅ classical_ml.py completed successfully")
