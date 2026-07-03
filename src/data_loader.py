"""
src/data_loader.py
==================
Load the SAMSum dataset from HuggingFace and compute statistics.
"""

import pandas as pd
import numpy as np
from datasets import load_dataset

from src.config import DATASET_NAME, DIALOGUE_COL, SUMMARY_COL, RAW_DIR
from src.utils import get_logger, timer

logger = get_logger(__name__)


@timer
def load_samsum() -> dict:
    """
    Load SAMSum dataset from HuggingFace Hub.

    Returns:
        dict with keys 'train', 'validation', 'test',
        each a HuggingFace Dataset object.
    """
    logger.info("Loading SAMSum dataset from HuggingFace...")
    dataset = load_dataset(DATASET_NAME)
    for split in ["train", "validation", "test"]:
        logger.info(f"  {split}: {len(dataset[split])} samples")
    return dataset


def dataset_to_dataframe(dataset, split: str = "train") -> pd.DataFrame:
    """Convert a HuggingFace Dataset split to a pandas DataFrame."""
    return dataset[split].to_pandas()


def get_dataset_statistics(df: pd.DataFrame) -> dict:
    """
    Compute descriptive statistics for a dialogue/summary DataFrame.

    Returns:
        dict with keys for dialogue and summary length stats.
    """
    # Word counts
    df = df.copy()
    df["dialogue_words"] = df[DIALOGUE_COL].astype(str).str.split().str.len()
    df["summary_words"]  = df[SUMMARY_COL].astype(str).str.split().str.len()

    # Turn counts (lines in dialogue)
    df["num_turns"] = df[DIALOGUE_COL].astype(str).apply(
        lambda d: len([l for l in d.split("\n") if l.strip()])
    )

    # Speaker counts
    import re
    def count_speakers(dialogue: str) -> int:
        speakers = set()
        for line in dialogue.split("\n"):
            match = re.match(r"^([^:]+):", line.strip())
            if match:
                speakers.add(match.group(1).strip())
        return len(speakers)

    df["num_speakers"] = df[DIALOGUE_COL].astype(str).apply(count_speakers)

    # Compression ratio
    df["compression_ratio"] = df["summary_words"] / df["dialogue_words"].clip(lower=1)

    stats = {
        "total_samples": len(df),
        "dialogue_words": {
            "mean":   round(df["dialogue_words"].mean(), 1),
            "median": round(df["dialogue_words"].median(), 1),
            "min":    int(df["dialogue_words"].min()),
            "max":    int(df["dialogue_words"].max()),
            "p90":    round(df["dialogue_words"].quantile(0.90), 1),
            "p95":    round(df["dialogue_words"].quantile(0.95), 1),
        },
        "summary_words": {
            "mean":   round(df["summary_words"].mean(), 1),
            "median": round(df["summary_words"].median(), 1),
            "min":    int(df["summary_words"].min()),
            "max":    int(df["summary_words"].max()),
        },
        "turns": {
            "mean": round(df["num_turns"].mean(), 1),
            "max":  int(df["num_turns"].max()),
        },
        "speakers": {
            "mean": round(df["num_speakers"].mean(), 1),
            "max":  int(df["num_speakers"].max()),
        },
        "compression_ratio_mean": round(df["compression_ratio"].mean(), 3),
    }
    return stats, df


def save_splits_to_csv(dataset):
    """Save all splits as CSV for offline access."""
    import os
    os.makedirs(RAW_DIR, exist_ok=True)
    for split in ["train", "validation", "test"]:
        path = RAW_DIR / f"{split}.csv"
        dataset[split].to_pandas().to_csv(path, index=False)
        logger.info(f"  Saved {split} → {path}")


if __name__ == "__main__":
    ds = load_samsum()
    stats, _ = get_dataset_statistics(dataset_to_dataframe(ds, "train"))
    print("Train stats:", stats)
