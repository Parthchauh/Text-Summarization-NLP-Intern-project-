"""
week3_metrics.py
================
ROUGE metrics computation for Week 3 transformer experiments.

Uses the HuggingFace `evaluate` library for consistent scoring.
"""

import logging
import numpy as np
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# Lazy-load evaluate to avoid import overhead
_rouge_metric = None


def _get_rouge():
    """Lazy-load the ROUGE metric from the evaluate library."""
    global _rouge_metric
    if _rouge_metric is None:
        import evaluate
        _rouge_metric = evaluate.load("rouge")
    return _rouge_metric


def compute_rouge(
    predictions: List[str],
    references: List[str],
    use_stemmer: bool = True,
) -> Dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L between predictions and references.

    Parameters
    ----------
    predictions : list of str
        Generated summaries.
    references : list of str
        Gold-standard summaries.
    use_stemmer : bool
        Whether to apply Porter stemmer.

    Returns
    -------
    dict
        Keys: rouge1, rouge2, rougeL — values in [0, 100] scale.
    """
    rouge = _get_rouge()
    results = rouge.compute(
        predictions=predictions,
        references=references,
        use_stemmer=use_stemmer,
    )
    return {
        "rouge1": round(results["rouge1"] * 100, 2),
        "rouge2": round(results["rouge2"] * 100, 2),
        "rougeL": round(results["rougeL"] * 100, 2),
    }


def compute_rouge_df(df, pred_col: str, ref_col: str) -> Dict[str, float]:
    """
    Compute ROUGE from DataFrame columns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing prediction and reference columns.
    pred_col : str
        Column name for predictions.
    ref_col : str
        Column name for references.

    Returns
    -------
    dict with rouge1, rouge2, rougeL.
    """
    preds = df[pred_col].astype(str).tolist()
    refs = df[ref_col].astype(str).tolist()
    return compute_rouge(preds, refs)


def make_compute_metrics_fn(tokenizer):
    """
    Create a compute_metrics function compatible with Seq2SeqTrainer.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizer
        Tokenizer for decoding.

    Returns
    -------
    callable
        Function that takes EvalPrediction and returns metrics dict.
    """
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred

        # Decode predictions
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_preds = [p.strip() for p in decoded_preds]

        # Replace -100 in labels (padding) with pad_token_id before decoding
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_labels = [l.strip() for l in decoded_labels]

        # Compute ROUGE
        scores = compute_rouge(decoded_preds, decoded_labels)
        return scores

    return compute_metrics
