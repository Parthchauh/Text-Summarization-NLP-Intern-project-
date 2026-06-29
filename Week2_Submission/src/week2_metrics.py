"""
week2_metrics.py
================
Classification metrics for Week 2 extractive sentence classification
and an optional ROUGE bridge to Week 1 metrics.

Functions
---------
compute_all_metrics(y_true, y_pred) -> dict
    Returns accuracy, precision, recall, f1_macro, f1_weighted,
    classification_report, and confusion_matrix.
compute_rouge_for_extraction(dialogues, predictions, references) -> dict
    Converts classifier decisions back to extracted text and computes ROUGE.
"""

import time
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Optional ROUGE bridge from Week 1 – import gracefully
try:
    import sys
    import os
    _root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from metrics import compute_rouge as _compute_rouge
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Primary classification metric
# ---------------------------------------------------------------------------

def compute_all_metrics(y_true, y_pred, labels=None) -> dict:
    """
    Compute a full suite of binary / multiclass classification metrics.

    Parameters
    ----------
    y_true : array-like
        Ground-truth labels.
    y_pred : array-like
        Predicted labels.
    labels : list, optional
        Explicit list of label names for the classification report.

    Returns
    -------
    dict
        Keys: accuracy, precision_macro, recall_macro, f1_macro,
              precision_weighted, recall_weighted, f1_weighted,
              classification_report (str), confusion_matrix (ndarray).
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    clf_report = classification_report(
        y_true, y_pred,
        target_names=labels if labels else None,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred)

    return {
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "classification_report": clf_report,
        "confusion_matrix": cm,
    }


def compute_metrics_with_time(y_true, y_pred, train_time_s: float, labels=None) -> dict:
    """Wraps compute_all_metrics and appends training time."""
    metrics = compute_all_metrics(y_true, y_pred, labels=labels)
    metrics["train_time_s"] = float(train_time_s)
    return metrics


# ---------------------------------------------------------------------------
# ROUGE bridge (optional)
# ---------------------------------------------------------------------------

def compute_rouge_for_extraction(
    sentence_lists: list,
    pred_masks: list,
    references: list,
) -> dict:
    """
    Convert binary extraction masks to text and compute ROUGE against references.

    Parameters
    ----------
    sentence_lists : list of list of str
        Per-dialogue lists of sentences.
    pred_masks : list of list of int
        Per-dialogue binary masks (1 = selected, 0 = not selected).
    references : list of str
        Gold summaries.

    Returns
    -------
    dict with avg_rouge1, avg_rouge2, avg_rougeL.
    """
    if not ROUGE_AVAILABLE:
        return {"avg_rouge1": None, "avg_rouge2": None, "avg_rougeL": None,
                "note": "rouge_score not available"}

    r1_scores, r2_scores, rl_scores = [], [], []
    for sents, mask, ref in zip(sentence_lists, pred_masks, references):
        selected = [s for s, m in zip(sents, mask) if m == 1]
        prediction = " ".join(selected) if selected else sents[0] if sents else ""
        scores = _compute_rouge(ref, prediction)
        r1_scores.append(scores.get("rouge1", 0.0))
        r2_scores.append(scores.get("rouge2", 0.0))
        rl_scores.append(scores.get("rougeL", 0.0))

    return {
        "avg_rouge1": float(np.mean(r1_scores)),
        "avg_rouge2": float(np.mean(r2_scores)),
        "avg_rougeL": float(np.mean(rl_scores)),
    }


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def format_metrics_table(results: dict) -> str:
    """Pretty-print a dict of model_name -> metrics dict as a table string."""
    header = (
        f"{'Model':<35} {'Acc':>6} {'P-Mac':>7} {'R-Mac':>7} "
        f"{'F1-Mac':>7} {'F1-Wt':>7} {'Time(s)':>8}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for name, m in results.items():
        lines.append(
            f"{name:<35} {m.get('accuracy', 0):>6.4f} "
            f"{m.get('precision_macro', 0):>7.4f} "
            f"{m.get('recall_macro', 0):>7.4f} "
            f"{m.get('f1_macro', 0):>7.4f} "
            f"{m.get('f1_weighted', 0):>7.4f} "
            f"{m.get('train_time_s', 0):>8.2f}"
        )
    lines.append(sep)
    return "\n".join(lines)


if __name__ == "__main__":
    import numpy as np
    y_true = [0, 0, 1, 1, 0, 1, 0, 1]
    y_pred = [0, 1, 1, 0, 0, 1, 0, 1]
    m = compute_all_metrics(y_true, y_pred, labels=["Not Selected", "Selected"])
    print("Accuracy:", m["accuracy"])
    print("F1 Macro:", m["f1_macro"])
    print(m["classification_report"])
    print("✅ week2_metrics.py completed successfully")
