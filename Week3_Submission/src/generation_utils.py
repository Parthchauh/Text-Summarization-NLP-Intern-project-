"""
generation_utils.py
===================
Decoding strategy comparison for trained seq2seq models.

Compares greedy, beam search (4 / 8 beams), and nucleus sampling
on ROUGE and generation latency.
"""

import time
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from pathlib import Path

import torch

from .week3_metrics import compute_rouge

logger = logging.getLogger(__name__)

WEEK3_ROOT = Path(__file__).resolve().parent.parent
METRICS_DIR = WEEK3_ROOT / "results" / "metrics"


STRATEGIES = {
    "greedy": {
        "label": "Greedy Decoding",
        "kwargs": {},
    },
    "beam4": {
        "label": "Beam Search (k=4)",
        "kwargs": {"num_beams": 4, "early_stopping": True},
    },
    "beam8": {
        "label": "Beam Search (k=8)",
        "kwargs": {"num_beams": 8, "early_stopping": True},
    },
    "nucleus": {
        "label": "Nucleus Sampling (p=0.92)",
        "kwargs": {"do_sample": True, "top_p": 0.92, "temperature": 0.7},
    },
}


def _generate_batch(
    model,
    tokenizer,
    dialogues: List[str],
    max_input_len: int,
    max_gen_len: int,
    prefix: str,
    gen_kwargs: dict,
    batch_size: int = 8,
) -> List[str]:
    """Generate summaries for a list of dialogues with given kwargs."""
    device = model.device
    all_summaries = []

    for i in range(0, len(dialogues), batch_size):
        batch = dialogues[i:i + batch_size]
        inputs = tokenizer(
            [prefix + d for d in batch],
            max_length=max_input_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_gen_len,
                **gen_kwargs,
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        all_summaries.extend([s.strip() for s in decoded])

    return all_summaries


def compare_decoding_strategies(
    model,
    tokenizer,
    test_dialogues: List[str],
    test_references: List[str],
    n_samples: int = 100,
    max_input_len: int = 512,
    max_gen_len: int = 128,
    prefix: str = "",
    batch_size: int = 8,
) -> pd.DataFrame:
    """
    Compare decoding strategies on a subset of test data.

    Parameters
    ----------
    model : PreTrainedModel
        Fine-tuned seq2seq model.
    tokenizer : PreTrainedTokenizer
        Associated tokenizer.
    test_dialogues : list of str
        Raw dialogue texts.
    test_references : list of str
        Gold summaries.
    n_samples : int
        Number of samples to evaluate (default: 100).
    max_input_len : int
        Max tokenizer input length.
    max_gen_len : int
        Max generation length.
    prefix : str
        Input prefix (e.g. "summarize: " for T5).
    batch_size : int
        Batch size for generation.

    Returns
    -------
    pd.DataFrame
        One row per strategy with ROUGE scores and timing.
    """
    # Subsample
    dialogues = test_dialogues[:n_samples]
    references = test_references[:n_samples]

    rows = []
    for strat_name, strat_info in STRATEGIES.items():
        logger.info("Running strategy: %s (%s) on %d samples ...",
                     strat_name, strat_info["label"], len(dialogues))

        t0 = time.time()
        predictions = _generate_batch(
            model, tokenizer, dialogues,
            max_input_len, max_gen_len, prefix,
            strat_info["kwargs"], batch_size,
        )
        elapsed = time.time() - t0

        scores = compute_rouge(predictions, references)
        avg_time_ms = (elapsed / len(dialogues)) * 1000

        rows.append({
            "Strategy": strat_info["label"],
            "Strategy_Key": strat_name,
            "ROUGE-1": scores["rouge1"],
            "ROUGE-2": scores["rouge2"],
            "ROUGE-L": scores["rougeL"],
            "Avg_Time_ms": round(avg_time_ms, 1),
            "Total_Time_s": round(elapsed, 1),
            "N_Samples": len(dialogues),
        })
        logger.info(
            "  %s — R1: %.2f | R2: %.2f | RL: %.2f | %.1f ms/sample",
            strat_name, scores["rouge1"], scores["rouge2"],
            scores["rougeL"], avg_time_ms,
        )

    df = pd.DataFrame(rows)

    # Save
    import os
    os.makedirs(str(METRICS_DIR), exist_ok=True)
    save_path = str(METRICS_DIR / "generation_strategy_comparison.csv")
    df.to_csv(save_path, index=False)
    logger.info("Strategy comparison saved to %s", save_path)

    return df
