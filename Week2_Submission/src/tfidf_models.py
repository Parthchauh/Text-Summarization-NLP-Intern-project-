"""
tfidf_models.py
===============
TF-IDF feature extraction pipeline for extractive sentence classification.

The module reframes the SAMSum summarization task as a binary sentence
classification problem: each dialogue sentence is labelled as *selected*
(1) or *not selected* (0) based on its ROUGE-L overlap with the gold summary.

Classes
-------
TFIDFPipeline
    End-to-end pipeline: vectorize → train → predict → evaluate → persist.
"""

import os
import re
import time
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple, List, Dict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
import joblib

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
ROUGE_THRESHOLD = 0.30  # sentence with ROUGE-L ≥ threshold → selected


# ======================================================================
#  Utility: create extractive labels from dialogue + gold summary
# ======================================================================

def _rouge_l_sentence(sentence: str, reference: str) -> float:
    """Compute ROUGE-L f-measure between a single sentence and the full reference."""
    if rouge_scorer is None:
        # Fallback: simple word-overlap ratio
        s_words = set(sentence.lower().split())
        r_words = set(reference.lower().split())
        if not s_words or not r_words:
            return 0.0
        overlap = len(s_words & r_words)
        return 2 * overlap / (len(s_words) + len(r_words))
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference, sentence)
    return float(scores["rougeL"].fmeasure)


def _split_dialogue_to_sentences(dialogue: str) -> List[str]:
    """
    Split a dialogue into individual sentences / turns.
    Handles SAMSum-style ``Speaker: text`` newline-delimited format
    and falls back to simple sentence splitting.
    """
    if not isinstance(dialogue, str) or not dialogue.strip():
        return []
    # Try SAMSum newline format first
    lines = [l.strip() for l in dialogue.split("\n") if l.strip()]
    if len(lines) >= 2:
        # Remove speaker tags if present (e.g. "Amanda: ...")
        cleaned = []
        for line in lines:
            parts = line.split(":", 1)
            if len(parts) == 2 and len(parts[0].split()) <= 3:
                cleaned.append(parts[1].strip())
            else:
                cleaned.append(line)
        return [s for s in cleaned if s]
    # Fallback: split on sentence-ending punctuation
    import nltk
    try:
        return nltk.sent_tokenize(dialogue)
    except Exception:
        return [s.strip() for s in re.split(r'[.!?]+', dialogue) if s.strip()]


def create_extractive_labels(
    dialogues: pd.Series,
    summaries: pd.Series,
    rouge_threshold: float = ROUGE_THRESHOLD,
) -> Tuple[List[str], List[int], List[int]]:
    """
    Build a flat sentence-level dataset with binary labels.

    Parameters
    ----------
    dialogues : pd.Series of str
    summaries : pd.Series of str
    rouge_threshold : float
        ROUGE-L threshold for labelling a sentence as "selected".

    Returns
    -------
    all_sentences : list of str
    all_labels    : list of int  (0 / 1)
    all_dialogue_ids : list of int  (maps each sentence back to its dialogue)
    """
    all_sentences: List[str] = []
    all_labels: List[int] = []
    all_dialogue_ids: List[int] = []

    for idx, (dialogue, summary) in enumerate(zip(dialogues, summaries)):
        sents = _split_dialogue_to_sentences(str(dialogue))
        ref = str(summary)
        if not sents:
            continue
        for sent in sents:
            score = _rouge_l_sentence(sent, ref)
            label = 1 if score >= rouge_threshold else 0
            all_sentences.append(sent)
            all_labels.append(label)
            all_dialogue_ids.append(idx)

    return all_sentences, all_labels, all_dialogue_ids


# ======================================================================
#  TFIDFPipeline
# ======================================================================

class TFIDFPipeline:
    """
    End-to-end TF-IDF + classifier pipeline for extractive sentence
    classification on dialogue data.

    Parameters
    ----------
    max_features : int
        Maximum number of TF-IDF features.
    ngram_range : tuple of (int, int)
        n-gram range for the vectorizer, e.g. (1, 3).
    use_char : bool
        If True, use character-level n-grams instead of word-level.
    rouge_threshold : float
        ROUGE-L threshold for the extractive labelling step.

    Attributes
    ----------
    vectorizer : TfidfVectorizer
    model : fitted sklearn estimator (set after ``fit``).
    """

    def __init__(
        self,
        max_features: int = 10000,
        ngram_range: tuple = (1, 3),
        use_char: bool = False,
        rouge_threshold: float = ROUGE_THRESHOLD,
    ):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.use_char = use_char
        self.rouge_threshold = rouge_threshold

        analyzer = "char_wb" if use_char else "word"
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            analyzer=analyzer,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        self.model = None
        self._train_time: float = 0.0

    # ------------------------------------------------------------------
    #  Label creation (convenience wrapper)
    # ------------------------------------------------------------------

    def create_labels(
        self,
        dialogues: pd.Series,
        summaries: pd.Series,
    ) -> Tuple[List[str], List[int], List[int]]:
        """Delegate to module-level ``create_extractive_labels``."""
        return create_extractive_labels(
            dialogues, summaries, rouge_threshold=self.rouge_threshold,
        )

    # ------------------------------------------------------------------
    #  Fit / predict
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: list,
        y_train: list,
        model_name: str = "logistic_regression",
        param_grid: dict = None,
        cv: int = 3,
    ) -> dict:
        """
        Vectorize training sentences and fit a classifier with GridSearchCV.

        Parameters
        ----------
        X_train : list of str
            Training sentences.
        y_train : list of int
            Binary labels.
        model_name : str
            One of 'logistic_regression', 'svm', 'naive_bayes', 'random_forest'.
        param_grid : dict, optional
            Hyperparameter grid for GridSearchCV.
        cv : int
            Cross-validation folds.

        Returns
        -------
        dict  with keys: best_params, best_score, train_time_s
        """
        X_vec = self.vectorizer.fit_transform(X_train)

        estimator = self._get_estimator(model_name)
        if param_grid is None:
            param_grid = self._default_grid(model_name)

        logger.info(
            "Fitting %s via GridSearchCV (cv=%d, grid=%s) ...",
            model_name, cv, param_grid,
        )
        t0 = time.time()
        search = GridSearchCV(
            estimator,
            param_grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_vec, y_train)
        self._train_time = time.time() - t0

        self.model = search.best_estimator_
        return {
            "best_params": search.best_params_,
            "best_score": float(search.best_score_),
            "train_time_s": self._train_time,
        }

    def predict(self, X_test: list) -> np.ndarray:
        """Transform and predict."""
        X_vec = self.vectorizer.transform(X_test)
        return self.model.predict(X_vec)

    def evaluate(self, X_test: list, y_test: list) -> dict:
        """Predict + compute full classification metrics."""
        from .week2_metrics import compute_metrics_with_time
        y_pred = self.predict(X_test)
        return compute_metrics_with_time(
            y_test, y_pred,
            train_time_s=self._train_time,
            labels=["Not Selected", "Selected"],
        )

    # ------------------------------------------------------------------
    #  Feature importance
    # ------------------------------------------------------------------

    def get_feature_importance(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (feature_names, coefficients).
        Works for linear models (LR, SVM). For tree models returns feature_importances_.
        """
        names = np.array(self.vectorizer.get_feature_names_out())
        if hasattr(self.model, "coef_"):
            coefs = self.model.coef_[0] if self.model.coef_.ndim > 1 else self.model.coef_
        elif hasattr(self.model, "feature_importances_"):
            coefs = self.model.feature_importances_
        else:
            coefs = np.zeros(len(names))
        return names, np.array(coefs)

    # ------------------------------------------------------------------
    #  Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        """Save vectorizer + model to disk with joblib."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({"vectorizer": self.vectorizer, "model": self.model}, path)
        logger.info("TFIDFPipeline saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "TFIDFPipeline":
        """Load a saved pipeline."""
        data = joblib.load(path)
        obj = cls.__new__(cls)
        obj.vectorizer = data["vectorizer"]
        obj.model = data["model"]
        obj._train_time = 0.0
        return obj

    # ------------------------------------------------------------------
    #  Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_estimator(name: str):
        name = name.lower()
        if name in ("logistic_regression", "lr"):
            return LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED,
            )
        if name in ("svm", "linear_svc"):
            return LinearSVC(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_SEED,
            )
        if name in ("naive_bayes", "nb"):
            return MultinomialNB()
        if name in ("random_forest", "rf"):
            return RandomForestClassifier(
                n_estimators=100, class_weight="balanced",
                random_state=RANDOM_SEED, n_jobs=-1,
            )
        raise ValueError(f"Unknown model: {name}")

    @staticmethod
    def _default_grid(name: str) -> dict:
        name = name.lower()
        if name in ("logistic_regression", "lr"):
            return {"C": [0.1, 1.0, 10.0]}
        if name in ("svm", "linear_svc"):
            return {"C": [0.1, 1.0, 10.0]}
        if name in ("naive_bayes", "nb"):
            return {"alpha": [0.1, 0.5, 1.0]}
        if name in ("random_forest", "rf"):
            return {"n_estimators": [50, 100], "max_depth": [None, 20]}
        return {}


if __name__ == "__main__":
    # Quick smoke test
    sentences = [
        "hi how are you", "i am fine", "let's meet tomorrow",
        "sure thing", "ok bye", "see you later",
    ]
    labels = [0, 0, 1, 0, 0, 1]
    pipe = TFIDFPipeline(max_features=500, ngram_range=(1, 2))
    info = pipe.fit(sentences, labels, model_name="logistic_regression")
    print("Best params:", info["best_params"])
    preds = pipe.predict(sentences)
    print("Predictions:", preds)
    names, coefs = pipe.get_feature_importance()
    print("Top features:", names[np.argsort(np.abs(coefs))[-5:]])
    print("✅ tfidf_models.py completed successfully")
