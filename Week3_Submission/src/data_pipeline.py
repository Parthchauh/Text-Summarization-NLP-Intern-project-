"""
data_pipeline.py
================
Data loading and tokenization for Week 3 transformer experiments.

Handles:
- Loading SAMSum CSVs from data/processed/
- Converting pandas DataFrames to HuggingFace Datasets
- Tokenizing with model-specific tokenizers
- Dynamic padding via DataCollatorForSeq2Seq
"""

import os
import logging
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, List
from datasets import Dataset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq

logger = logging.getLogger(__name__)

WEEK3_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = WEEK3_ROOT.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"


# ----------------------------------------------------------------------
#  Load SAMSum splits
# ----------------------------------------------------------------------

def load_samsum_splits(
    data_dir: str = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load train / validation / test splits from CSV files.

    Parameters
    ----------
    data_dir : str, optional
        Path to directory containing the CSV files.
        Defaults to project data/processed/.

    Returns
    -------
    (train_df, val_df, test_df) : tuple of pd.DataFrame
        Each has columns: dialogue, summary (at minimum).
    """
    data_dir = Path(data_dir) if data_dir else DATA_DIR

    def _load(split: str) -> pd.DataFrame:
        candidates = [
            data_dir / f"{split}_preprocessed.csv",
            data_dir / f"{split}_processed.csv",
            data_dir / f"{split}.csv",
        ]
        for p in candidates:
            if p.exists():
                df = pd.read_csv(p)
                # Normalise column names
                col_map = {}
                for c in df.columns:
                    cl = c.lower()
                    if "dialogue" in cl:
                        col_map.setdefault(c, "dialogue")
                    elif "summary" in cl:
                        col_map.setdefault(c, "summary")
                df = df.rename(columns=col_map)
                # Ensure required columns exist
                assert "dialogue" in df.columns, f"Missing 'dialogue' column in {p}"
                assert "summary" in df.columns, f"Missing 'summary' column in {p}"
                df["dialogue"] = df["dialogue"].fillna("")
                df["summary"] = df["summary"].fillna("")
                logger.info("Loaded %s split from %s (%d rows)", split, p, len(df))
                return df
        raise FileNotFoundError(
            f"Could not find {split} data in {data_dir}. "
            f"Tried: {[str(c) for c in candidates]}"
        )

    train_df = _load("train")
    val_df = _load("validation")
    test_df = _load("test")
    return train_df, val_df, test_df


# ----------------------------------------------------------------------
#  DataFrame → HuggingFace Dataset with tokenization
# ----------------------------------------------------------------------

def df_to_hf_dataset(
    df: pd.DataFrame,
    tokenizer,
    max_input_len: int = 512,
    max_target_len: int = 128,
    prefix: str = "",
) -> Dataset:
    """
    Convert a pandas DataFrame to a tokenized HuggingFace Dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'dialogue' and 'summary' columns.
    tokenizer : PreTrainedTokenizer
        HuggingFace tokenizer for the target model.
    max_input_len : int
        Maximum number of tokens for the input (dialogue).
    max_target_len : int
        Maximum number of tokens for the target (summary).
    prefix : str
        Text to prepend to each dialogue (e.g. "summarize: " for T5).

    Returns
    -------
    Dataset
        Tokenized HuggingFace dataset with input_ids, attention_mask, labels.
    """
    dataset = Dataset.from_pandas(df[["dialogue", "summary"]].reset_index(drop=True))

    def _tokenize(examples):
        inputs = [prefix + d for d in examples["dialogue"]]
        targets = examples["summary"]

        model_inputs = tokenizer(
            inputs,
            max_length=max_input_len,
            truncation=True,
            padding=False,  # DataCollator handles padding
        )

        # Tokenize targets
        labels = tokenizer(
            text_target=targets,
            max_length=max_target_len,
            truncation=True,
            padding=False,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = dataset.map(
        _tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Tokenizing",
    )
    return tokenized


# ----------------------------------------------------------------------
#  Decode predictions
# ----------------------------------------------------------------------

def decode_predictions(
    predictions,
    tokenizer,
    skip_special_tokens: bool = True,
) -> List[str]:
    """
    Decode model output token IDs to text strings.

    Parameters
    ----------
    predictions : array-like
        Token ID arrays from model.generate() or trainer.predict().
    tokenizer : PreTrainedTokenizer
        Tokenizer used for decoding.
    skip_special_tokens : bool
        Whether to remove special tokens from output.

    Returns
    -------
    list of str
        Decoded text strings.
    """
    import numpy as np
    preds = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
    decoded = tokenizer.batch_decode(preds, skip_special_tokens=skip_special_tokens)
    return [s.strip() for s in decoded]


# ----------------------------------------------------------------------
#  Data collator helper
# ----------------------------------------------------------------------

def get_data_collator(tokenizer, model):
    """Return a DataCollatorForSeq2Seq with dynamic padding."""
    return DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
    )
