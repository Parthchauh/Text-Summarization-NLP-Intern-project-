"""
embedding_models.py
===================
Embedding pipelines for dialogue sentence classification.

Supported embedding types
-------------------------
- **word2vec** : Train gensim Word2Vec on the SAMSum corpus.
- **glove**    : Use pretrained GloVe vectors via gensim downloader.
- **fasttext** : Use gensim FastText (handles OOV via sub-word info).
- **sbert**    : Sentence-BERT (all-MiniLM-L6-v2) via sentence-transformers.

Classes
-------
EmbeddingPipeline
    Build embeddings → encode texts → train classifier → predict.
"""

import os
import time
import logging
import warnings
import numpy as np
from typing import List, Optional, Tuple

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
EMB_DIM_DEFAULT = 100

# ======================================================================
#  EmbeddingPipeline
# ======================================================================

class EmbeddingPipeline:
    """
    Unified pipeline for embedding-based sentence classification.

    Parameters
    ----------
    embedding_type : str
        One of ``'word2vec'``, ``'glove'``, ``'fasttext'``, ``'sbert'``.
    embedding_dim : int
        Dimensionality for trainable models (Word2Vec / FastText).
    """

    VALID_TYPES = {"word2vec", "glove", "fasttext", "sbert"}

    def __init__(
        self,
        embedding_type: str = "word2vec",
        embedding_dim: int = EMB_DIM_DEFAULT,
    ):
        embedding_type = embedding_type.lower()
        if embedding_type not in self.VALID_TYPES:
            raise ValueError(
                f"Unknown embedding_type '{embedding_type}'. "
                f"Choose from {self.VALID_TYPES}"
            )
        self.embedding_type = embedding_type
        self.embedding_dim = embedding_dim
        self._model = None       # gensim model or sentence-transformers model
        self._classifier = None  # sklearn classifier
        self._train_time: float = 0.0
        self._scaler = StandardScaler()

    # ------------------------------------------------------------------
    #  1. Build / load embeddings
    # ------------------------------------------------------------------

    def build_embeddings(self, corpus: List[List[str]], **kwargs):
        """
        Train or load embedding vectors.

        Parameters
        ----------
        corpus : list of list of str
            Tokenized sentences (list of word lists).
        **kwargs
            Forwarded to the underlying gensim trainer.
        """
        if self.embedding_type == "word2vec":
            self._build_word2vec(corpus, **kwargs)
        elif self.embedding_type == "fasttext":
            self._build_fasttext(corpus, **kwargs)
        elif self.embedding_type == "glove":
            self._load_glove(**kwargs)
        elif self.embedding_type == "sbert":
            self._load_sbert(**kwargs)

    def _build_word2vec(self, corpus, **kw):
        from gensim.models import Word2Vec
        defaults = dict(
            vector_size=self.embedding_dim, window=5, min_count=2,
            sg=1, workers=4, seed=RANDOM_SEED, epochs=10,
        )
        defaults.update(kw)
        logger.info("Training Word2Vec (dim=%d) on %d sentences ...",
                     defaults["vector_size"], len(corpus))
        self._model = Word2Vec(sentences=corpus, **defaults)
        self.embedding_dim = defaults["vector_size"]

    def _build_fasttext(self, corpus, **kw):
        from gensim.models import FastText
        defaults = dict(
            vector_size=self.embedding_dim, window=5, min_count=2,
            sg=1, workers=4, seed=RANDOM_SEED, epochs=10,
        )
        defaults.update(kw)
        logger.info("Training FastText (dim=%d) on %d sentences ...",
                     defaults["vector_size"], len(corpus))
        self._model = FastText(sentences=corpus, **defaults)
        self.embedding_dim = defaults["vector_size"]

    def _load_glove(self, **kw):
        import gensim.downloader as api
        model_name = kw.get("model_name", "glove-wiki-gigaword-100")
        logger.info("Loading pretrained GloVe: %s ...", model_name)
        self._model = api.load(model_name)
        self.embedding_dim = self._model.vector_size

    def _load_sbert(self, **kw):
        from sentence_transformers import SentenceTransformer
        model_name = kw.get("model_name", "all-MiniLM-L6-v2")
        logger.info("Loading Sentence-BERT model: %s ...", model_name)
        self._model = SentenceTransformer(model_name)
        # Dimension will be determined on first encode

    # ------------------------------------------------------------------
    #  2. Encode texts → feature vectors
    # ------------------------------------------------------------------

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Convert a list of raw text strings to dense feature vectors.

        Returns
        -------
        np.ndarray of shape (n_texts, embedding_dim)
        """
        if self.embedding_type == "sbert":
            return self._encode_sbert(texts)
        else:
            return self._encode_avg(texts)

    def _encode_avg(self, texts: List[str]) -> np.ndarray:
        """Average word-vectors for each text (Word2Vec / GloVe / FastText)."""
        embeddings = []
        for text in texts:
            words = text.lower().split()
            vecs = []
            for w in words:
                vec = self._get_word_vector(w)
                if vec is not None:
                    vecs.append(vec)
            if vecs:
                embeddings.append(np.mean(vecs, axis=0))
            else:
                embeddings.append(np.zeros(self.embedding_dim))
        return np.array(embeddings, dtype=np.float32)

    def _get_word_vector(self, word: str) -> Optional[np.ndarray]:
        """Retrieve a single word vector with OOV fallback (zero-vector for GloVe)."""
        if self._model is None:
            return None
        try:
            if self.embedding_type in ("word2vec", "fasttext"):
                return self._model.wv[word]
            else:  # glove (KeyedVectors)
                return self._model[word]
        except KeyError:
            return None  # OOV → caller will use zero-vector fallback

    def _encode_sbert(self, texts: List[str]) -> np.ndarray:
        """Encode with Sentence-BERT."""
        vecs = self._model.encode(
            texts, batch_size=128, show_progress_bar=True, convert_to_numpy=True,
        )
        self.embedding_dim = vecs.shape[1]
        return vecs

    # ------------------------------------------------------------------
    #  3. Fit classifier on embeddings
    # ------------------------------------------------------------------

    def fit_classifier(
        self,
        X: np.ndarray,
        y,
        model_name: str = "logistic_regression",
        param_grid: dict = None,
        cv: int = 3,
    ) -> dict:
        """
        Fit an sklearn classifier on pre-computed embeddings.

        Parameters
        ----------
        X : ndarray of shape (n, dim)
        y : array-like of labels
        model_name : str  ('logistic_regression' | 'svm')
        param_grid : dict, optional
        cv : int

        Returns
        -------
        dict  with best_params, best_score, train_time_s.
        """
        estimator = self._get_estimator(model_name)
        if param_grid is None:
            param_grid = self._default_grid(model_name)

        X_scaled = self._scaler.fit_transform(X)

        logger.info("Fitting %s with GridSearchCV (cv=%d) ...", model_name, cv)
        t0 = time.time()
        search = GridSearchCV(
            estimator, param_grid, cv=cv,
            scoring="f1_macro", n_jobs=-1, refit=True,
        )
        search.fit(X_scaled, y)
        self._train_time = time.time() - t0
        self._classifier = search.best_estimator_

        return {
            "best_params": search.best_params_,
            "best_score": float(search.best_score_),
            "train_time_s": self._train_time,
        }

    # ------------------------------------------------------------------
    #  4. Predict
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict labels from embeddings."""
        X_scaled = self._scaler.transform(X)
        return self._classifier.predict(X_scaled)

    def evaluate(self, X: np.ndarray, y) -> dict:
        """Predict + full classification metrics."""
        from .week2_metrics import compute_metrics_with_time
        y_pred = self.predict(X)
        return compute_metrics_with_time(
            y, y_pred,
            train_time_s=self._train_time,
            labels=["Not Selected", "Selected"],
        )

    # ------------------------------------------------------------------
    #  5. Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        """Save the full pipeline (embedding model + classifier + scaler)."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "embedding_type": self.embedding_type,
            "embedding_dim": self.embedding_dim,
            "classifier": self._classifier,
            "scaler": self._scaler,
        }
        # Gensim models saved separately
        if self.embedding_type in ("word2vec", "fasttext") and self._model is not None:
            emb_path = path + ".gensim"
            self._model.save(emb_path)
            payload["gensim_path"] = emb_path
        joblib.dump(payload, path)
        logger.info("EmbeddingPipeline saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "EmbeddingPipeline":
        """Load a saved pipeline."""
        payload = joblib.load(path)
        obj = cls(
            embedding_type=payload["embedding_type"],
            embedding_dim=payload["embedding_dim"],
        )
        obj._classifier = payload["classifier"]
        obj._scaler = payload["scaler"]
        # Optionally reload gensim model
        gensim_path = payload.get("gensim_path")
        if gensim_path and os.path.exists(gensim_path):
            if obj.embedding_type == "word2vec":
                from gensim.models import Word2Vec
                obj._model = Word2Vec.load(gensim_path)
            elif obj.embedding_type == "fasttext":
                from gensim.models import FastText
                obj._model = FastText.load(gensim_path)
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
        raise ValueError(f"Unknown classifier: {name}")

    @staticmethod
    def _default_grid(name: str) -> dict:
        name = name.lower()
        if name in ("logistic_regression", "lr"):
            return {"C": [0.1, 1.0, 10.0]}
        if name in ("svm", "linear_svc"):
            return {"C": [0.1, 1.0, 10.0]}
        return {}


if __name__ == "__main__":
    # Quick smoke test with Word2Vec
    corpus = [
        ["hi", "how", "are", "you"],
        ["i", "am", "fine", "thanks"],
        ["let", "us", "meet", "tomorrow"],
        ["sure", "thing"],
        ["ok", "bye"],
        ["see", "you", "later"],
    ]
    texts = [" ".join(ws) for ws in corpus]
    labels = [0, 0, 1, 0, 0, 1]

    pipe = EmbeddingPipeline(embedding_type="word2vec", embedding_dim=50)
    pipe.build_embeddings(corpus)
    X = pipe.encode(texts)
    print("Encoded shape:", X.shape)
    info = pipe.fit_classifier(X, labels, model_name="logistic_regression")
    print("Best params:", info["best_params"])
    preds = pipe.predict(X)
    print("Predictions:", preds)
    print("✅ embedding_models.py completed successfully")
