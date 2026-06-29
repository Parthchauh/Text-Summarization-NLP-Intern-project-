import os
import time
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from rouge_score import rouge_scorer
except ImportError:
    raise ImportError("rouge-score is required. Please install it using: pip install rouge-score")

try:
    from src.config import METRICS_DIR, ROUGE_KEYS
    from src.baseline_models import (
        first_sentence_baseline,
        last_sentence_baseline,
        longest_sentence_baseline,
        lead_3_sentences_baseline
    )
except ImportError:
    from config import METRICS_DIR, ROUGE_KEYS
    from baseline_models import (
        first_sentence_baseline,
        last_sentence_baseline,
        longest_sentence_baseline,
        lead_3_sentences_baseline
    )

def compute_rouge(reference: str, prediction: str) -> dict[str, float]:
    """
    Computes ROUGE-1, ROUGE-2, and ROUGE-L F1 scores for a single prediction and reference pair.
    
    Args:
        reference (str): Reference ground truth summary.
        prediction (str): Generated candidate summary.
        
    Returns:
        dict[str, float]: Dictionary of fmeasure scores for rouge1, rouge2, and rougeL.
    """
    # Instantiate rouge scorer with required metrics
    scorer = rouge_scorer.RougeScorer(ROUGE_KEYS, use_stemmer=True)
    
    # Handle empty edge cases gracefully
    if not reference.strip() or not prediction.strip():
        return {k: 0.0 for k in ROUGE_KEYS}
        
    scores = scorer.score(reference, prediction)
    return {k: float(scores[k].fmeasure) for k in ROUGE_KEYS}

def evaluate_baseline_on_dataset(
    df: pd.DataFrame, 
    baseline_func, 
    text_column: str = "cleaned_dialogue", 
    ref_column: str = "cleaned_summary"
) -> dict:
    """
    Evaluates a single baseline summarizer on a pandas DataFrame.
    Measures performance (ROUGE-1, ROUGE-2, ROUGE-L) and latency.
    
    Args:
        df (pd.DataFrame): Dataframe containing dialogue and reference columns.
        baseline_func (callable): The summarization baseline function to evaluate.
        text_column (str): Dialogue source text column.
        ref_column (str): Reference summary column.
        
    Returns:
        dict: Summary dict containing individual ROUGE scores, latencies, and global statistics.
    """
    n_samples = len(df)
    r1_scores = []
    r2_scores = []
    rl_scores = []
    latencies = []
    predictions = []
    
    for idx, row in df.iterrows():
        dialogue = str(row[text_column])
        reference = str(row[ref_column])
        
        # Measure prediction latency
        t_start = time.perf_counter()
        pred = baseline_func(dialogue)
        t_end = time.perf_counter()
        
        latency_ms = (t_end - t_start) * 1000.0
        latencies.append(latency_ms)
        predictions.append(pred)
        
        scores = compute_rouge(reference, pred)
        r1_scores.append(scores["rouge1"])
        r2_scores.append(scores["rouge2"])
        rl_scores.append(scores["rougeL"])
        
    return {
        "predictions": predictions,
        "rouge1": r1_scores,
        "rouge2": r2_scores,
        "rougeL": rl_scores,
        "latency_ms": latencies,
        "avg_rouge1": float(np.mean(r1_scores)),
        "avg_rouge2": float(np.mean(r2_scores)),
        "avg_rougeL": float(np.mean(rl_scores)),
        "avg_latency_ms": float(np.mean(latencies)),
        "n_evaluated": n_samples
    }

def evaluate_all_baselines(
    df: pd.DataFrame, 
    text_column: str = "cleaned_dialogue", 
    ref_column: str = "cleaned_summary"
) -> dict[str, dict]:
    """
    Evaluates all 4 baseline systems on a dataframe and aggregates results.
    
    Args:
        df (pd.DataFrame): Input evaluation dataset.
        text_column (str): Dialogue source column.
        ref_column (str): Reference summary column.
        
    Returns:
        dict[str, dict]: Dictionary maps baseline names to their full evaluation profiles.
    """
    baselines = {
        "First Sentence": first_sentence_baseline,
        "Last Sentence": last_sentence_baseline,
        "Longest Sentence": longest_sentence_baseline,
        "Lead-3 Sentences": lead_3_sentences_baseline
    }
    
    results = {}
    for name, func in baselines.items():
        results[name] = evaluate_baseline_on_dataset(df, func, text_column, ref_column)
        
    return results

def find_best_worst_examples(
    df: pd.DataFrame, 
    predictions: list[str], 
    rL_scores: list[str], 
    top_k: int = 3
) -> dict[str, list[dict]]:
    """
    Identifies the best and worst examples based on ROUGE-L scores for qualitative study.
    """
    indices = np.argsort(rL_scores)
    
    worst_indices = indices[:top_k]
    best_indices = indices[-top_k:][::-1]
    
    examples = {"best": [], "worst": []}
    
    for idx in best_indices:
        examples["best"].append({
            "index": int(idx),
            "dialogue": df.iloc[idx]["dialogue"],
            "reference": df.iloc[idx]["summary"],
            "prediction": predictions[idx],
            "rougeL": float(rL_scores[idx])
        })
        
    for idx in worst_indices:
        examples["worst"].append({
            "index": int(idx),
            "dialogue": df.iloc[idx]["dialogue"],
            "reference": df.iloc[idx]["summary"],
            "prediction": predictions[idx],
            "rougeL": float(rL_scores[idx])
        })
        
    return examples

def save_metrics_to_csv(results: dict[str, dict], save_path: Path = METRICS_DIR / "week1_baseline.csv"):
    """
    Formats baseline run stats as a structured Pandas DataFrame and saves as CSV.
    Columns: Method, ROUGE-1, ROUGE-2, ROUGE-L, Avg_Latency_ms, N_Evaluated
    """
    os.makedirs(save_path.parent, exist_ok=True)
    rows = []
    for name, data in results.items():
        rows.append({
            "Method": name,
            "ROUGE-1": round(data["avg_rouge1"], 4),
            "ROUGE-2": round(data["avg_rouge2"], 4),
            "ROUGE-L": round(data["avg_rougeL"], 4),
            "Avg_Latency_ms": round(data["avg_latency_ms"], 4),
            "N_Evaluated": int(data["n_evaluated"])
        })
        
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(save_path, index=False, encoding="utf-8")
    return metrics_df

if __name__ == "__main__":
    ref = "Amanda will help John with his homework tonight."
    pred = "Amanda can help John tonight with his homework."
    print("ROUGE score test:", compute_rouge(ref, pred))
    print("✅ src/metrics.py completed successfully")
