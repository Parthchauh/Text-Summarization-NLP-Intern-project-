"""
evaluation.py
=============
Comprehensive evaluation module for Week 5 — Evaluation & Comparison.

Provides:
  - ROUGE scoring (1, 2, L)
  - BERTScore computation
  - Length-based analysis (summary length distributions, compression ratio)
  - Error categorization (hallucination, truncation, repetition, etc.)
  - Qualitative example selection (best / worst / median)
  - Human-evaluation proxy scoring
  - Statistical significance testing (bootstrap)
"""

import logging
import re
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
#  ROUGE SCORING
# ═══════════════════════════════════════════════════════════════════════════

def compute_rouge_scores(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L scores.

    Returns dict with keys: ROUGE-1, ROUGE-2, ROUGE-L (scaled to 0-100).
    """
    import evaluate
    rouge = evaluate.load("rouge")
    results = rouge.compute(
        predictions=predictions,
        references=references,
        use_stemmer=True,
    )
    return {
        "ROUGE-1": round(results["rouge1"] * 100, 2),
        "ROUGE-2": round(results["rouge2"] * 100, 2),
        "ROUGE-L": round(results["rougeL"] * 100, 2),
    }


def compute_rouge_per_sample(
    predictions: List[str],
    references: List[str],
) -> pd.DataFrame:
    """
    Compute per-sample ROUGE scores for detailed analysis.
    Returns a DataFrame with one row per sample.
    """
    import evaluate
    rouge = evaluate.load("rouge")
    rows = []
    for pred, ref in zip(predictions, references):
        res = rouge.compute(
            predictions=[pred],
            references=[ref],
            use_stemmer=True,
        )
        rows.append({
            "ROUGE-1": round(res["rouge1"] * 100, 2),
            "ROUGE-2": round(res["rouge2"] * 100, 2),
            "ROUGE-L": round(res["rougeL"] * 100, 2),
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
#  BERTSCORE
# ═══════════════════════════════════════════════════════════════════════════

def compute_bertscore(
    predictions: List[str],
    references: List[str],
    model_type: str = "microsoft/deberta-xlarge-mnli",
    batch_size: int = 32,
) -> Dict[str, float]:
    """
    Compute BERTScore (Precision, Recall, F1).

    Uses deberta-xlarge-mnli by default (recommended by BERTScore authors).
    Falls back to distilbert-base-uncased if the larger model is unavailable.
    """
    try:
        from bert_score import score as bert_score_fn

        P, R, F1 = bert_score_fn(
            predictions,
            references,
            model_type=model_type,
            batch_size=batch_size,
            verbose=False,
        )
        return {
            "BERTScore-P": round(P.mean().item() * 100, 2),
            "BERTScore-R": round(R.mean().item() * 100, 2),
            "BERTScore-F1": round(F1.mean().item() * 100, 2),
        }
    except Exception as e:
        logger.warning("BERTScore computation failed: %s. Trying fallback model...", e)
        try:
            from bert_score import score as bert_score_fn
            P, R, F1 = bert_score_fn(
                predictions,
                references,
                model_type="distilbert-base-uncased",
                batch_size=batch_size,
                verbose=False,
            )
            return {
                "BERTScore-P": round(P.mean().item() * 100, 2),
                "BERTScore-R": round(R.mean().item() * 100, 2),
                "BERTScore-F1": round(F1.mean().item() * 100, 2),
            }
        except Exception as e2:
            logger.error("BERTScore fallback also failed: %s", e2)
            return {"BERTScore-P": 0.0, "BERTScore-R": 0.0, "BERTScore-F1": 0.0}


# ═══════════════════════════════════════════════════════════════════════════
#  LENGTH & COMPRESSION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def compute_length_stats(
    predictions: List[str],
    references: List[str],
    dialogues: List[str],
) -> Dict[str, float]:
    """
    Compute length-based statistics:
      - Avg prediction/reference lengths (in words)
      - Compression ratio (dialogue_len / summary_len)
      - Length ratio (pred_len / ref_len)
    """
    pred_lens = [len(p.split()) for p in predictions]
    ref_lens = [len(r.split()) for r in references]
    dial_lens = [len(d.split()) for d in dialogues]

    comp_ratios = [
        d / max(p, 1) for d, p in zip(dial_lens, pred_lens)
    ]
    len_ratios = [
        p / max(r, 1) for p, r in zip(pred_lens, ref_lens)
    ]

    return {
        "avg_pred_len_words": round(np.mean(pred_lens), 1),
        "avg_ref_len_words": round(np.mean(ref_lens), 1),
        "avg_dialogue_len_words": round(np.mean(dial_lens), 1),
        "avg_compression_ratio": round(np.mean(comp_ratios), 2),
        "avg_length_ratio": round(np.mean(len_ratios), 2),
        "std_pred_len": round(np.std(pred_lens), 1),
        "std_ref_len": round(np.std(ref_lens), 1),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  ERROR ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

def categorize_errors(
    predictions: List[str],
    references: List[str],
    dialogues: List[str],
) -> pd.DataFrame:
    """
    Categorize each prediction into error types:
      - hallucination:  prediction mentions names/entities not in the dialogue
      - truncation:     prediction is less than 50% the length of the reference
      - repetition:     prediction contains repeated phrases (3+ word n-grams)
      - good:           no obvious error detected
    """
    rows = []
    for i, (pred, ref, dial) in enumerate(zip(predictions, references, dialogues)):
        errors = []

        # --- Hallucination: names in pred that are NOT in dialogue ---
        pred_words = set(re.findall(r'\b[A-Z][a-z]+\b', pred))
        dial_words = set(re.findall(r'\b[A-Z][a-z]+\b', dial))
        hallucinated_names = pred_words - dial_words - {
            "The", "This", "That", "Monday", "Tuesday", "Wednesday",
            "Thursday", "Friday", "Saturday", "Sunday",
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        }
        if hallucinated_names:
            errors.append("hallucination")

        # --- Truncation: pred much shorter than ref ---
        pred_len = len(pred.split())
        ref_len = len(ref.split())
        if pred_len < ref_len * 0.5 and ref_len > 5:
            errors.append("truncation")

        # --- Repetition: repeated 3-grams ---
        words = pred.lower().split()
        if len(words) >= 6:
            trigrams = [tuple(words[j:j+3]) for j in range(len(words) - 2)]
            trigram_counts = Counter(trigrams)
            if any(c > 1 for c in trigram_counts.values()):
                errors.append("repetition")

        if not errors:
            errors.append("good")

        rows.append({
            "index": i,
            "errors": ", ".join(errors),
            "error_count": len([e for e in errors if e != "good"]),
            "pred_len": pred_len,
            "ref_len": ref_len,
        })

    return pd.DataFrame(rows)


def summarize_errors(error_df: pd.DataFrame) -> Dict[str, int]:
    """Count occurrences of each error type."""
    all_errors = []
    for err_str in error_df["errors"]:
        all_errors.extend(err_str.split(", "))
    return dict(Counter(all_errors))


# ═══════════════════════════════════════════════════════════════════════════
#  QUALITATIVE EXAMPLE SELECTION
# ═══════════════════════════════════════════════════════════════════════════

def select_qualitative_examples(
    predictions: List[str],
    references: List[str],
    dialogues: List[str],
    per_sample_rouge: pd.DataFrame,
    n: int = 5,
) -> Dict[str, pd.DataFrame]:
    """
    Select qualitative examples:
      - best:   top-n by ROUGE-2
      - worst:  bottom-n by ROUGE-2
      - median: n samples closest to median ROUGE-2
    """
    df = pd.DataFrame({
        "dialogue": dialogues,
        "reference": references,
        "prediction": predictions,
        "ROUGE-1": per_sample_rouge["ROUGE-1"],
        "ROUGE-2": per_sample_rouge["ROUGE-2"],
        "ROUGE-L": per_sample_rouge["ROUGE-L"],
    })

    # Best
    best = df.nlargest(n, "ROUGE-2").reset_index(drop=True)

    # Worst
    worst = df.nsmallest(n, "ROUGE-2").reset_index(drop=True)

    # Median
    median_val = df["ROUGE-2"].median()
    df["dist_to_median"] = abs(df["ROUGE-2"] - median_val)
    median_examples = df.nsmallest(n, "dist_to_median").drop(columns="dist_to_median").reset_index(drop=True)

    return {"best": best, "worst": worst, "median": median_examples}


# ═══════════════════════════════════════════════════════════════════════════
#  BOOTSTRAP SIGNIFICANCE TESTING
# ═══════════════════════════════════════════════════════════════════════════

def bootstrap_significance(
    scores_a: List[float],
    scores_b: List[float],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Bootstrap test to check if model B is significantly better than model A.

    Returns:
      - mean_diff: mean difference (B - A)
      - ci_lower, ci_upper: 95% confidence interval of the difference
      - p_value: approximate p-value (fraction of bootstrap samples where diff <= 0)
    """
    rng = np.random.RandomState(seed)
    scores_a = np.array(scores_a)
    scores_b = np.array(scores_b)
    n = len(scores_a)
    assert len(scores_b) == n, "Score lists must be same length"

    diffs = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        diff = scores_b[idx].mean() - scores_a[idx].mean()
        diffs.append(diff)

    diffs = np.array(diffs)
    mean_diff = float(scores_b.mean() - scores_a.mean())
    ci_lower = float(np.percentile(diffs, 2.5))
    ci_upper = float(np.percentile(diffs, 97.5))
    p_value = float(np.mean(diffs <= 0))

    return {
        "mean_diff": round(mean_diff, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "p_value": round(p_value, 4),
        "significant_at_005": p_value < 0.05,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  CROSS-WEEK COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def build_cross_week_table(
    week_results: Dict[str, Dict[str, float]],
) -> pd.DataFrame:
    """
    Build a comparison table across all weeks.

    Parameters
    ----------
    week_results : dict
        Keys are model names, values are dicts with ROUGE-1, ROUGE-2, ROUGE-L keys.
        Example: {
            "Lead-3 (W1)":      {"ROUGE-1": 21.87, "ROUGE-2": 8.22, "ROUGE-L": 17.81},
            "T5-small (W3)":    {"ROUGE-1": 38.65, "ROUGE-2": 15.70, "ROUGE-L": 31.74},
            "T5 + Aug 30% (W4)": {"ROUGE-1": 41.20, "ROUGE-2": 17.80, "ROUGE-L": 34.50},
        }
    """
    rows = []
    for model_name, scores in week_results.items():
        rows.append({"Model": model_name, **scores})
    return pd.DataFrame(rows)
