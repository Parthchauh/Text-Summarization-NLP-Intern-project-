import os
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import transformers
    from transformers import AutoTokenizer
    # Suppress length warnings since we are intentionally counting without truncation
    transformers.logging.set_verbosity_error()
except ImportError:
    raise ImportError("transformers is required. Please install it using: pip install transformers")

try:
    from src.config import TOKENIZER_NAME, MAX_TOKEN_LENGTH
except ImportError:
    from config import TOKENIZER_NAME, MAX_TOKEN_LENGTH

_tokenizer_cache = {}

def get_hf_tokenizer(model_name: str = TOKENIZER_NAME):
    """
    Loads and caches the HuggingFace AutoTokenizer.
    
    Args:
        model_name (str): Hugging Face model identifier.
        
    Returns:
        AutoTokenizer: Loaded tokenizer instance.
    """
    global _tokenizer_cache
    if model_name not in _tokenizer_cache:
        # Load Fast tokenizer if available, fallback to default
        _tokenizer_cache[model_name] = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    return _tokenizer_cache[model_name]

def count_tokens(text: str, tokenizer=None) -> int:
    """
    Computes the token count for a text sequence using the given tokenizer.
    
    Args:
        text (str): Input text sequence.
        tokenizer: Pre-initialized AutoTokenizer. If None, loads config default.
        
    Returns:
        int: Token count.
    """
    if not isinstance(text, str) or not text.strip():
        return 0
    if tokenizer is None:
        tokenizer = get_hf_tokenizer()
    return len(tokenizer.encode(text, add_special_tokens=True))

def analyze_token_lengths(df: pd.DataFrame, column: str = "dialogue", tokenizer=None) -> dict:
    """
    Analyzes token length distribution statistics for a specific column in a dataframe.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        column (str): Target text column name.
        tokenizer: Tokenizer instance.
        
    Returns:
        dict: Token distribution metrics (mean, median, min, max, 90th percentile, 95th percentile).
    """
    if tokenizer is None:
        tokenizer = get_hf_tokenizer()
        
    token_lengths = df[column].astype(str).apply(lambda x: count_tokens(x, tokenizer=tokenizer)).values
    
    if len(token_lengths) == 0:
        return {
            "mean": 0.0,
            "median": 0.0,
            "min": 0,
            "max": 0,
            "p90": 0.0,
            "p95": 0.0,
            "lengths": []
        }
        
    return {
        "mean": float(np.mean(token_lengths)),
        "median": float(np.median(token_lengths)),
        "min": int(np.min(token_lengths)),
        "max": int(np.max(token_lengths)),
        "p90": float(np.percentile(token_lengths, 90)),
        "p95": float(np.percentile(token_lengths, 95)),
        "lengths": token_lengths.tolist()
    }

def check_truncation_impact(df: pd.DataFrame, column: str = "dialogue", max_len: int = MAX_TOKEN_LENGTH, tokenizer=None) -> dict:
    """
    Calculates the impact of truncation by computing the percentage of dialogues
    that exceed the max token length limit.
    
    Args:
        df (pd.DataFrame): Dataframe to analyze.
        column (str): The column of texts.
        max_len (int): Maximum token budget.
        tokenizer: AutoTokenizer instance.
        
    Returns:
        dict: Summary metrics containing count and fraction of truncated samples.
    """
    if tokenizer is None:
        tokenizer = get_hf_tokenizer()
        
    token_lengths = df[column].astype(str).apply(lambda x: count_tokens(x, tokenizer=tokenizer)).values
    total_samples = len(token_lengths)
    
    if total_samples == 0:
        return {
            "total_samples": 0,
            "truncated_count": 0,
            "truncated_percentage": 0.0,
            "max_exceeded_by": 0
        }
        
    truncated_count = int(np.sum(token_lengths > max_len))
    truncated_pct = float((truncated_count / total_samples) * 100)
    max_exceeded_by = int(np.max(token_lengths) - max_len) if truncated_count > 0 else 0
    
    return {
        "total_samples": total_samples,
        "truncated_count": truncated_count,
        "truncated_percentage": truncated_pct,
        "max_exceeded_by": max_exceeded_by
    }

if __name__ == "__main__":
    test_text = "Good morning everyone. Welcome to our weekly sync!"
    print("Test Token Count (t5-small):", count_tokens(test_text))
    print("✅ src/tokenizer_utils.py completed successfully")
