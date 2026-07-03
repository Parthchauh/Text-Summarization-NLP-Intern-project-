"""
src/evaluate.py
===============
Evaluation module: ROUGE-1/2/L, BERTScore, and model comparison.
"""

import os
import time
import pandas as pd
import numpy as np
from tqdm import tqdm

from rouge_score import rouge_scorer

from src.config import ROUGE_KEYS, METRICS_DIR
from src.utils import get_logger

logger = get_logger(__name__)


def compute_rouge(prediction: str, reference: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, ROUGE-L F1 scores (0–100 scale).

    Args:
        prediction: Generated summary.
        reference: Gold reference summary.

    Returns:
        dict with 'ROUGE-1', 'ROUGE-2', 'ROUGE-L' scores.
    """
    if not prediction.strip() or not reference.strip():
        return {"ROUGE-1": 0.0, "ROUGE-2": 0.0, "ROUGE-L": 0.0}

    scorer = rouge_scorer.RougeScorer(ROUGE_KEYS, use_stemmer=True)
    scores = scorer.score(reference, prediction)

    return {
        "ROUGE-1": round(scores["rouge1"].fmeasure * 100, 2),
        "ROUGE-2": round(scores["rouge2"].fmeasure * 100, 2),
        "ROUGE-L": round(scores["rougeL"].fmeasure * 100, 2),
    }


def compute_bertscore(predictions: list, references: list) -> dict:
    """
    Compute BERTScore (Precision, Recall, F1) over a batch.

    Args:
        predictions: List of generated summaries.
        references: List of reference summaries.

    Returns:
        dict with 'BERTScore-P', 'BERTScore-R', 'BERTScore-F1' (averages).
    """
    try:
        from bert_score import score as bert_score_fn

        logger.info("Computing BERTScore (this may take a minute)...")
        P, R, F1 = bert_score_fn(
            predictions, references,
            lang="en", verbose=False,
            model_type="microsoft/deberta-xlarge-mnli",
        )
        return {
            "BERTScore-P":  round(P.mean().item(), 4),
            "BERTScore-R":  round(R.mean().item(), 4),
            "BERTScore-F1": round(F1.mean().item(), 4),
        }
    except Exception as e:
        logger.warning(f"BERTScore computation failed: {e}")
        return {
            "BERTScore-P": 0.0,
            "BERTScore-R": 0.0,
            "BERTScore-F1": 0.0,
        }


def evaluate_predictions(predictions: list, references: list,
                         compute_bert: bool = True) -> dict:
    """
    Evaluate a list of predictions against references.

    Returns:
        dict with average ROUGE and optionally BERTScore metrics,
        plus per-sample scores.
    """
    r1_scores, r2_scores, rl_scores = [], [], []

    for pred, ref in zip(predictions, references):
        scores = compute_rouge(pred, ref)
        r1_scores.append(scores["ROUGE-1"])
        r2_scores.append(scores["ROUGE-2"])
        rl_scores.append(scores["ROUGE-L"])

    result = {
        "ROUGE-1": round(np.mean(r1_scores), 2),
        "ROUGE-2": round(np.mean(r2_scores), 2),
        "ROUGE-L": round(np.mean(rl_scores), 2),
        "per_sample": {
            "ROUGE-1": r1_scores,
            "ROUGE-2": r2_scores,
            "ROUGE-L": rl_scores,
        },
    }

    if compute_bert:
        bert_scores = compute_bertscore(predictions, references)
        result.update(bert_scores)

    return result


def evaluate_baselines(dialogues: list, references: list) -> dict:
    """
    Run all baseline models and evaluate them.

    Returns:
        dict mapping baseline name → evaluation metrics.
    """
    from src.baseline_models import BASELINES

    results = {}
    for name, func in BASELINES.items():
        predictions = [func(d) for d in dialogues]
        metrics = evaluate_predictions(predictions, references, compute_bert=False)
        results[name] = {
            "ROUGE-1": metrics["ROUGE-1"],
            "ROUGE-2": metrics["ROUGE-2"],
            "ROUGE-L": metrics["ROUGE-L"],
        }
        logger.info(f"  {name}: R1={metrics['ROUGE-1']:.2f} "
                    f"R2={metrics['ROUGE-2']:.2f} RL={metrics['ROUGE-L']:.2f}")
    return results


def evaluate_transformer(dialogues: list, references: list,
                         model, tokenizer, model_type: str = "t5",
                         compute_bert: bool = True) -> dict:
    """
    Evaluate a transformer model on test data.

    Returns:
        dict with ROUGE, BERTScore metrics and list of predictions.
    """
    from src.inference import summarize

    predictions = []
    latencies = []

    logger.info(f"Generating summaries for {len(dialogues)} samples...")
    for i, dialogue in enumerate(tqdm(dialogues, desc="Evaluating")):
        result = summarize(dialogue, model, tokenizer, model_type)
        predictions.append(result["summary"])
        latencies.append(result["latency_ms"])

    metrics = evaluate_predictions(predictions, references, compute_bert=compute_bert)
    metrics["predictions"] = predictions
    metrics["avg_latency_ms"] = round(np.mean(latencies), 1)

    return metrics


def build_result_table(baseline_results: dict, transformer_results: dict,
                       transformer_name: str = "T5-small (ours)") -> pd.DataFrame:
    """
    Build a comparison DataFrame and save as result_table.csv.

    Returns:
        DataFrame with columns: Model, ROUGE-1, ROUGE-2, ROUGE-L, BERTScore-F1, Notes
    """
    rows = []

    # Baselines
    for name, metrics in baseline_results.items():
        rows.append({
            "Model": name,
            "ROUGE-1": metrics["ROUGE-1"],
            "ROUGE-2": metrics["ROUGE-2"],
            "ROUGE-L": metrics["ROUGE-L"],
            "BERTScore-F1": "-",
            "Notes": "Extractive baseline",
        })

    # Transformer
    rows.append({
        "Model": transformer_name,
        "ROUGE-1": transformer_results["ROUGE-1"],
        "ROUGE-2": transformer_results["ROUGE-2"],
        "ROUGE-L": transformer_results["ROUGE-L"],
        "BERTScore-F1": transformer_results.get("BERTScore-F1", "-"),
        "Notes": "Fine-tuned on SAMSum",
    })

    df = pd.DataFrame(rows)

    # Save
    os.makedirs(METRICS_DIR, exist_ok=True)
    save_path = METRICS_DIR / "result_table.csv"
    df.to_csv(save_path, index=False)
    logger.info(f"✅ Result table saved → {save_path}")

    return df


def find_best_worst_examples(
    dialogues: list, references: list, predictions: list,
    rl_scores: list, top_k: int = 5,
) -> dict:
    """
    Find the best and worst predictions by ROUGE-L for qualitative analysis.
    """
    indices = np.argsort(rl_scores)
    worst_idx = indices[:top_k]
    best_idx = indices[-top_k:][::-1]

    examples = {"best": [], "worst": []}

    for idx in best_idx:
        examples["best"].append({
            "dialogue": dialogues[idx],
            "reference": references[idx],
            "prediction": predictions[idx],
            "ROUGE-L": rl_scores[idx],
        })

    for idx in worst_idx:
        examples["worst"].append({
            "dialogue": dialogues[idx],
            "reference": references[idx],
            "prediction": predictions[idx],
            "ROUGE-L": rl_scores[idx],
        })

    return examples


if __name__ == "__main__":
    pred = "Amanda will help John with his homework tonight."
    ref = "Amanda can help John tonight with his homework."
    print("ROUGE:", compute_rouge(pred, ref))
