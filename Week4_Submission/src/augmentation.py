"""
augmentation.py
===============
Data augmentation techniques for dialogue summarization.

Techniques:
  1. Back-Translation (EN → FR → EN) via Helsinki-NLP MarianMT
  2. Synonym Replacement via NLTK WordNet

Both produce paraphrased dialogues while keeping gold summaries unchanged.
"""

import logging
import random
import re
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
from transformers import MarianMTModel, MarianTokenizer

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Back-Translation
# ─────────────────────────────────────────────────────────────────────────────

class BackTranslator:
    """
    Performs back-translation: English → French → English.
    Creates natural paraphrases of input dialogues.

    Uses Helsinki-NLP MarianMT models (free, no API key needed).
    """

    EN_FR_MODEL = "Helsinki-NLP/opus-mt-en-fr"
    FR_EN_MODEL = "Helsinki-NLP/opus-mt-fr-en"

    def __init__(self, device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        logger.info("Loading EN→FR translation model (%s) ...", self.EN_FR_MODEL)
        self.en_fr_tokenizer = MarianTokenizer.from_pretrained(self.EN_FR_MODEL)
        self.en_fr_model = MarianMTModel.from_pretrained(self.EN_FR_MODEL).to(self.device)
        self.en_fr_model.eval()

        logger.info("Loading FR→EN translation model (%s) ...", self.FR_EN_MODEL)
        self.fr_en_tokenizer = MarianTokenizer.from_pretrained(self.FR_EN_MODEL)
        self.fr_en_model = MarianMTModel.from_pretrained(self.FR_EN_MODEL).to(self.device)
        self.fr_en_model.eval()

        logger.info("BackTranslator ready on %s", self.device)

    def _translate_batch(
        self,
        texts: List[str],
        model: MarianMTModel,
        tokenizer: MarianTokenizer,
        batch_size: int = 16,
    ) -> List[str]:
        """Translate a list of texts using the given MarianMT model."""
        all_translated: List[str] = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)

            with torch.no_grad():
                translated_ids = model.generate(**inputs, max_length=512, num_beams=4)

            decoded = tokenizer.batch_decode(translated_ids, skip_special_tokens=True)
            all_translated.extend(decoded)

        return all_translated

    def back_translate(
        self,
        texts: List[str],
        batch_size: int = 16,
    ) -> List[str]:
        """
        Back-translate texts: English → French → English.

        Parameters
        ----------
        texts : List[str]
            Input texts to paraphrase.
        batch_size : int
            Number of texts to process per batch.

        Returns
        -------
        List[str]
            Paraphrased versions of the input texts.
        """
        logger.info("Step 1/2 — Translating %d texts EN→FR ...", len(texts))
        french = self._translate_batch(
            texts, self.en_fr_model, self.en_fr_tokenizer, batch_size
        )

        logger.info("Step 2/2 — Translating %d texts FR→EN ...", len(texts))
        back_en = self._translate_batch(
            french, self.fr_en_model, self.fr_en_tokenizer, batch_size
        )

        return back_en


def augment_with_back_translation(
    train_df: pd.DataFrame,
    aug_ratio: float = 0.30,
    batch_size: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Augment training data using back-translation (EN→FR→EN).

    Only the dialogue column is augmented; gold summaries remain unchanged.

    Parameters
    ----------
    train_df : pd.DataFrame
        Original training data with 'dialogue' and 'summary' columns.
    aug_ratio : float
        Fraction of training samples to back-translate (0.30 = 30%).
    batch_size : int
        Batch size for the translation step.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Combined original + augmented dataset.
    """
    n_aug = int(len(train_df) * aug_ratio)
    logger.info(
        "Back-translation: augmenting %d/%d samples (%.0f%%) ...",
        n_aug, len(train_df), aug_ratio * 100,
    )

    subset = train_df.sample(n=n_aug, random_state=seed).reset_index(drop=True)
    dialogues = subset["dialogue"].tolist()

    # Instantiate translator (downloads models once, then cached)
    bt = BackTranslator()

    # Translate in progress-tracked chunks
    augmented_dialogues: List[str] = []
    for i in tqdm(range(0, len(dialogues), batch_size), desc="Back-translating"):
        chunk = dialogues[i : i + batch_size]
        augmented_dialogues.extend(bt.back_translate(chunk, batch_size=batch_size))

    # Build augmented DataFrame
    aug_df = subset.copy()
    aug_df["dialogue"] = augmented_dialogues
    aug_df["augmented"] = "back_translation"

    # Combine
    original = train_df.copy()
    original["augmented"] = "original"
    combined = pd.concat([original, aug_df], ignore_index=True)

    logger.info(
        "Dataset: %d original + %d augmented = %d total",
        len(original), len(aug_df), len(combined),
    )
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# Synonym Replacement
# ─────────────────────────────────────────────────────────────────────────────

def _replace_synonyms_text(text: str, replace_ratio: float = 0.15, seed: int = 42) -> str:
    """Replace a fraction of non-stopword words with a random WordNet synonym."""
    try:
        from nltk.corpus import wordnet, stopwords
        import nltk
        # Ensure required NLTK data is downloaded
        for pkg in ["wordnet", "stopwords", "averaged_perceptron_tagger", "punkt"]:
            try:
                nltk.data.find(f"corpora/{pkg}" if "tagger" not in pkg and "punkt" not in pkg else f"tokenizers/{pkg}" if "punkt" in pkg else f"taggers/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)

        stop_words = set(stopwords.words("english"))
    except ImportError:
        logger.warning("nltk not installed — synonym replacement skipped. Run: pip install nltk")
        return text

    random.seed(seed)
    words = text.split()
    n_replace = max(1, int(len(words) * replace_ratio))

    # Candidate indices: non-stopword, alphabetic, length > 3
    candidates = [
        i for i, w in enumerate(words)
        if w.lower() not in stop_words and w.isalpha() and len(w) > 3
    ]

    if not candidates:
        return text

    replace_indices = random.sample(candidates, min(n_replace, len(candidates)))

    new_words = words[:]
    for idx in replace_indices:
        word = words[idx]
        synsets = wordnet.synsets(word)
        synonyms = set()
        for syn in synsets:
            for lemma in syn.lemmas():
                candidate = lemma.name().replace("_", " ")
                if candidate.lower() != word.lower():
                    synonyms.add(candidate)
        if synonyms:
            new_words[idx] = random.choice(list(synonyms))

    return " ".join(new_words)


def augment_with_synonym_replacement(
    train_df: pd.DataFrame,
    aug_ratio: float = 0.30,
    replace_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Augment training data by randomly replacing words with synonyms.

    A simpler, faster alternative to back-translation. No GPU/internet required.

    Parameters
    ----------
    train_df : pd.DataFrame
        Original training data with 'dialogue' and 'summary' columns.
    aug_ratio : float
        Fraction of training samples to augment (0.30 = 30%).
    replace_ratio : float
        Fraction of words in each dialogue to replace with synonyms.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Combined original + augmented dataset.
    """
    n_aug = int(len(train_df) * aug_ratio)
    logger.info(
        "Synonym replacement: augmenting %d/%d samples (%.0f%%) ...",
        n_aug, len(train_df), aug_ratio * 100,
    )

    subset = train_df.sample(n=n_aug, random_state=seed).reset_index(drop=True)

    augmented_dialogues = [
        _replace_synonyms_text(d, replace_ratio=replace_ratio, seed=seed + i)
        for i, d in enumerate(tqdm(subset["dialogue"].tolist(), desc="Synonym replacement"))
    ]

    aug_df = subset.copy()
    aug_df["dialogue"] = augmented_dialogues
    aug_df["augmented"] = "synonym_replacement"

    original = train_df.copy()
    original["augmented"] = "original"
    combined = pd.concat([original, aug_df], ignore_index=True)

    logger.info(
        "Dataset: %d original + %d augmented = %d total",
        len(original), len(aug_df), len(combined),
    )
    return combined


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrapper
# ─────────────────────────────────────────────────────────────────────────────

def augment_dataset(
    train_df: pd.DataFrame,
    method: str = "back_translation",
    aug_ratio: float = 0.30,
    batch_size: int = 16,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Unified entry point for data augmentation.

    Parameters
    ----------
    train_df : pd.DataFrame
        Original training data.
    method : str
        Augmentation method: 'back_translation' or 'synonym_replacement'.
    aug_ratio : float
        Fraction of samples to augment.
    batch_size : int
        Batch size (back_translation only).
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Augmented dataset.
    """
    if method == "back_translation":
        return augment_with_back_translation(
            train_df, aug_ratio=aug_ratio, batch_size=batch_size, seed=seed
        )
    elif method == "synonym_replacement":
        return augment_with_synonym_replacement(
            train_df, aug_ratio=aug_ratio, seed=seed
        )
    else:
        raise ValueError(
            f"Unknown augmentation method '{method}'. "
            "Choose 'back_translation' or 'synonym_replacement'."
        )
