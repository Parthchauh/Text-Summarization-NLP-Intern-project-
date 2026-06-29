"""
run_week5.py
============
Week 5 — Evaluation & Comparison for Dialogue Summarization.

This script performs a comprehensive evaluation of all models built across
Weeks 1–4, including:
  1. Full ROUGE evaluation on test set (all model variants)
  2. BERTScore evaluation (semantic similarity)
  3. Per-sample error analysis (hallucination, truncation, repetition)
  4. Length and compression ratio analysis
  5. Bootstrap significance testing (W4 best vs W3 baseline)
  6. Cross-week comparison table and visualizations
  7. Qualitative example selection (best / worst / median)

Usage:
    python run_week5.py                  # Full evaluation (GPU recommended)
    python run_week5.py --fast           # Fast CPU test (subset of test set)
    python run_week5.py --skip-bertscore # Skip BERTScore (faster)
"""

import os
import sys
import time
import json
import logging
import argparse
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
)
from datasets import Dataset

# ── Paths ──────────────────────────────────────────────────────────────────
WEEK5_ROOT   = Path(__file__).resolve().parent
PROJECT_ROOT = WEEK5_ROOT.parent
RESULTS_DIR  = WEEK5_ROOT / "results"
METRICS_DIR  = RESULTS_DIR / "metrics"
PLOTS_DIR    = RESULTS_DIR / "plots"
LOG_DIR      = RESULTS_DIR / "experiment_logs"
DATA_DIR     = PROJECT_ROOT / "data" / "processed"

# Week 3/4 model directories (may or may not exist locally)
W3_MODELS_DIR = PROJECT_ROOT / "Week3_Submission" / "models"
W4_MODELS_DIR = PROJECT_ROOT / "Week4_Submission" / "models"

for d in [RESULTS_DIR, METRICS_DIR, PLOTS_DIR, LOG_DIR]:
    os.makedirs(str(d), exist_ok=True)

# ── Logging ─────────────────────────────────────────────────────────────────
LOG_FILE = LOG_DIR / "week5_run.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOG_FILE), mode="w"),
    ],
)
logger = logging.getLogger("week5")

# ── Known baselines (from previous weeks) ───────────────────────────────────
WEEK1_BASELINES = {
    "First Sentence (W1)":   {"ROUGE-1": 15.49, "ROUGE-2": 5.21,  "ROUGE-L": 13.19},
    "Last Sentence (W1)":    {"ROUGE-1": 10.08, "ROUGE-2": 3.57,  "ROUGE-L": 8.98},
    "Longest Sentence (W1)": {"ROUGE-1": 19.22, "ROUGE-2": 6.94,  "ROUGE-L": 16.20},
    "Lead-3 (W1)":           {"ROUGE-1": 21.87, "ROUGE-2": 8.22,  "ROUGE-L": 17.81},
}
WEEK3_T5 = {"ROUGE-1": 38.65, "ROUGE-2": 15.70, "ROUGE-L": 31.74}


# ═══════════════════════════════════════════════════════════════════════════
#  ARGUMENT PARSING
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="Week 5 — Evaluation & Comparison")
    parser.add_argument(
        "--fast", action="store_true",
        help="Fast CPU test: 200 test samples, skip BERTScore"
    )
    parser.add_argument(
        "--skip-bertscore", action="store_true",
        help="Skip BERTScore computation (faster)"
    )
    parser.add_argument(
        "--n-bootstrap", type=int, default=1000,
        help="Number of bootstrap samples for significance test (default: 1000)"
    )
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def load_test_data(max_samples: int = None) -> pd.DataFrame:
    """Load SAMSum test set from the project data directory."""
    for suffix in ["_preprocessed.csv", "_processed.csv", ".csv"]:
        p = DATA_DIR / f"test{suffix}"
        if p.exists():
            df = pd.read_csv(p)
            col_map = {}
            for c in df.columns:
                if "dialogue" in c.lower():
                    col_map[c] = "dialogue"
                elif "summary" in c.lower() or "abstract" in c.lower():
                    col_map[c] = "summary"
            df = df.rename(columns=col_map)
            df["dialogue"] = df["dialogue"].fillna("").astype(str)
            df["summary"]  = df["summary"].fillna("").astype(str)
            df = df[["dialogue", "summary"]].reset_index(drop=True)

            if max_samples:
                df = df.sample(min(max_samples, len(df)), random_state=42).reset_index(drop=True)
                logger.info("Using %d test samples (fast mode)", len(df))
            else:
                logger.info("Test set loaded: %d samples", len(df))
            return df

    raise FileNotFoundError(
        f"No test CSV found in {DATA_DIR}. "
        "Run Week 3 data pipeline first."
    )


def load_train_val_data(max_train=None):
    """Load train and validation sets."""
    def _load(split):
        for suffix in ["_preprocessed.csv", "_processed.csv", ".csv"]:
            p = DATA_DIR / f"{split}{suffix}"
            if p.exists():
                df = pd.read_csv(p)
                col_map = {}
                for c in df.columns:
                    if "dialogue" in c.lower():
                        col_map[c] = "dialogue"
                    elif "summary" in c.lower() or "abstract" in c.lower():
                        col_map[c] = "summary"
                df = df.rename(columns=col_map)
                df["dialogue"] = df["dialogue"].fillna("").astype(str)
                df["summary"]  = df["summary"].fillna("").astype(str)
                return df[["dialogue", "summary"]].reset_index(drop=True)
        raise FileNotFoundError(f"No {split} CSV found in {DATA_DIR}")

    train_df = _load("train")
    val_df   = _load("validation")

    if max_train:
        train_df = train_df.sample(min(max_train, len(train_df)), random_state=42).reset_index(drop=True)

    return train_df, val_df


# ═══════════════════════════════════════════════════════════════════════════
#  MODEL INFERENCE
# ═══════════════════════════════════════════════════════════════════════════

def generate_predictions_t5(
    test_df: pd.DataFrame,
    model_path: str = "t5-small",
    prefix: str = "summarize: ",
    max_input_len: int = 512,
    max_target_len: int = 128,
    batch_size: int = 8,
    num_beams: int = 4,
) -> list:
    """
    Generate summaries using a T5 model (pretrained or fine-tuned).
    """
    logger.info("Loading model from: %s", model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    predictions = []
    dialogues = test_df["dialogue"].tolist()

    for i in range(0, len(dialogues), batch_size):
        batch = dialogues[i:i+batch_size]
        inputs = tokenizer(
            [prefix + d for d in batch],
            max_length=max_input_len,
            truncation=True,
            padding=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=max_target_len,
                num_beams=num_beams,
                early_stopping=True,
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        predictions.extend([p.strip() for p in decoded])

    return predictions


def generate_lead3_predictions(test_df: pd.DataFrame) -> list:
    """Generate Lead-3 baseline predictions."""
    predictions = []
    for dialogue in test_df["dialogue"]:
        # Split dialogue into sentences
        sentences = [s.strip() for s in dialogue.replace("\r\n", "\n").split("\n") if s.strip()]
        lead3 = " ".join(sentences[:3]) if len(sentences) >= 3 else " ".join(sentences)
        predictions.append(lead3)
    return predictions


# ═══════════════════════════════════════════════════════════════════════════
#  TRAIN + EVALUATE A FRESH T5 FOR WEEK 5 COMPARISON
# ═══════════════════════════════════════════════════════════════════════════

def train_fresh_t5(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    cfg: dict,
    output_suffix: str,
    experiment_name: str,
) -> str:
    """
    Train a fresh T5-small and return the model directory path.
    This is used when no pre-trained checkpoint is available from W3/W4.
    """
    logger.info("Training fresh T5 for: %s", experiment_name)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])

    def tokenize_df(df):
        dataset = Dataset.from_pandas(df[["dialogue", "summary"]].reset_index(drop=True))
        def _tok(batch):
            inputs = [cfg["prefix"] + d for d in batch["dialogue"]]
            model_in = tokenizer(inputs, max_length=cfg["max_input_len"], truncation=True, padding=False)
            labels = tokenizer(text_target=batch["summary"], max_length=cfg["max_target_len"], truncation=True, padding=False)
            model_in["labels"] = labels["input_ids"]
            return model_in
        return dataset.map(_tok, batched=True, remove_columns=dataset.column_names)

    train_ds = tokenize_df(train_df)
    val_ds   = tokenize_df(val_df)

    rouge_metric = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds  = np.where(preds  != -100, preds,  tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds  = [p.strip() for p in tokenizer.batch_decode(preds,  skip_special_tokens=True)]
        decoded_labels = [l.strip() for l in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        res = rouge_metric.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
        return {
            "rouge1": round(res["rouge1"] * 100, 2),
            "rouge2": round(res["rouge2"] * 100, 2),
            "rougeL": round(res["rougeL"] * 100, 2),
        }

    output_dir = str(WEEK5_ROOT / "models" / f"t5_{output_suffix}")
    os.makedirs(output_dir, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=cfg["num_epochs"],
        max_steps=cfg.get("max_steps", -1),
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        warmup_steps=cfg["warmup_steps"],
        weight_decay=cfg["weight_decay"],
        learning_rate=cfg["learning_rate"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="rouge2",
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=cfg["max_target_len"],
        generation_num_beams=4,
        fp16=cfg.get("fp16", False),
        logging_steps=cfg.get("logging_steps", 50),
        report_to="none",
        seed=cfg["seed"],
        save_total_limit=1,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model,
            padding=True, label_pad_token_id=-100,
        ),
        compute_metrics=compute_metrics,
    )

    t0 = time.time()
    trainer.train()
    train_secs = round(time.time() - t0)
    logger.info("  Training complete in %ds", train_secs)

    # Save best model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    return output_dir


def find_model_path(candidate_dir: Path):
    """Helper to locate a model directory (root or checkpoint subdirectory)."""
    if not candidate_dir.exists():
        return None
    if (candidate_dir / "config.json").exists():
        return str(candidate_dir)
    # Check for checkpoint directories
    checkpoints = list(candidate_dir.glob("checkpoint-*"))
    if checkpoints:
        try:
            # Sort checkpoints by step number (e.g. checkpoint-50 -> 50)
            checkpoints = sorted(checkpoints, key=lambda p: int(p.name.split("-")[-1]))
            for checkpoint in reversed(checkpoints):
                if (checkpoint / "config.json").exists():
                    return str(checkpoint)
        except Exception as e:
            logger.warning("Error parsing checkpoints under %s: %s", candidate_dir, e)
    return None


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    t_total_start = time.time()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fast = args.fast

    logger.info("=" * 70)
    logger.info("  WEEK 5 — EVALUATION & COMPARISON")
    logger.info("  Device: %s | Fast mode: %s", device.upper(), fast)
    logger.info("=" * 70)

    # ── Config ──────────────────────────────────────────────────────────────
    cfg = {
        "model_name":     "t5-small",
        "prefix":         "summarize: ",
        "max_input_len":  256 if fast else 512,
        "max_target_len": 64  if fast else 128,
        "num_epochs":     1   if fast else 3,
        "max_steps":      50  if fast else -1,
        "batch_size":     8   if fast else 4,
        "learning_rate":  3e-4,
        "warmup_steps":   10  if fast else 200,
        "weight_decay":   0.01,
        "logging_steps":  10  if fast else 50,
        "seed":           42,
        "fp16":           torch.cuda.is_available(),
        "device":         device,
    }

    # ── Load data ────────────────────────────────────────────────────────────
    max_test = 200 if fast else None
    test_df = load_test_data(max_samples=max_test)

    max_train = 500 if fast else None
    train_df, val_df = load_train_val_data(max_train=max_train)

    # ── Evaluation module imports ────────────────────────────────────────────
    sys.path.insert(0, str(WEEK5_ROOT))
    from src.evaluation import (
        compute_rouge_scores,
        compute_rouge_per_sample,
        compute_bertscore,
        compute_length_stats,
        categorize_errors,
        summarize_errors,
        select_qualitative_examples,
        bootstrap_significance,
        build_cross_week_table,
    )
    from src.week5_visualization import (
        plot_cross_week_comparison,
        plot_rouge_distribution,
        plot_error_breakdown,
        plot_length_analysis,
        plot_radar_chart,
        plot_bootstrap_ci,
        plot_summary_dashboard,
    )

    all_results = {}
    all_predictions = {}

    # ══════════════════════════════════════════════════════════════════════
    #  Step 1: Lead-3 Baseline (W1) — re-run on test set
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info("  STEP 1: Lead-3 Baseline (W1)")
    logger.info("=" * 70)

    lead3_preds = generate_lead3_predictions(test_df)
    lead3_rouge = compute_rouge_scores(lead3_preds, test_df["summary"].tolist())
    all_results["Lead-3 (W1)"] = lead3_rouge
    all_predictions["Lead-3 (W1)"] = lead3_preds
    logger.info("  Lead-3 ROUGE: %s", lead3_rouge)

    # ══════════════════════════════════════════════════════════════════════
    #  Step 2: T5-small fine-tuned (W3 baseline) — train fresh or load
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info("  STEP 2: T5-small (W3 Baseline)")
    logger.info("=" * 70)

    # Check for saved W3 model
    w3_model_path = None
    for candidate in [
        W3_MODELS_DIR / "t5_small_samsum",
        W3_MODELS_DIR / "t5_small_fast",
        W3_MODELS_DIR / "t5_baseline",
    ]:
        path = find_model_path(candidate)
        if path:
            w3_model_path = path
            break

    if w3_model_path:
        logger.info("  Using saved W3 model: %s", w3_model_path)
    else:
        logger.info("  No saved W3 model found — training fresh baseline ...")
        w3_model_path = train_fresh_t5(
            train_df, val_df, cfg,
            output_suffix="w3_baseline",
            experiment_name="T5-small baseline (W3 re-train)",
        )

    w3_preds = generate_predictions_t5(
        test_df, model_path=w3_model_path,
        prefix=cfg["prefix"],
        max_input_len=cfg["max_input_len"],
        max_target_len=cfg["max_target_len"],
    )
    w3_rouge = compute_rouge_scores(w3_preds, test_df["summary"].tolist())
    all_results["T5-small (W3)"] = w3_rouge
    all_predictions["T5-small (W3)"] = w3_preds
    logger.info("  W3 T5 ROUGE: %s", w3_rouge)

    # ══════════════════════════════════════════════════════════════════════
    #  Step 3: T5 + Data Augmentation (W4 best) — train with augmentation
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info("  STEP 3: T5 + Augmentation (W4 Best)")
    logger.info("=" * 70)

    # Check for saved W4 model
    w4_model_path = None
    for candidate in [
        W4_MODELS_DIR / "t5_aug_bt30",
        W4_MODELS_DIR / "t5_aug_syn30",
        W4_MODELS_DIR / "t5_baseline_w4",
    ]:
        path = find_model_path(candidate)
        if path:
            w4_model_path = path
            break

    if w4_model_path:
        logger.info("  Using saved W4 model: %s", w4_model_path)
        w4_preds = generate_predictions_t5(
            test_df, model_path=w4_model_path,
            prefix=cfg["prefix"],
            max_input_len=cfg["max_input_len"],
            max_target_len=cfg["max_target_len"],
        )
    else:
        logger.info("  No saved W4 model found — training with synonym augmentation ...")
        # Use synonym augmentation (doesn't need MarianMT models)
        w4_aug_path = PROJECT_ROOT / "Week4_Submission" / "src"
        if w4_aug_path.exists():
            sys.path.insert(0, str(PROJECT_ROOT / "Week4_Submission"))
            try:
                from src.augmentation import augment_dataset
                aug_train = augment_dataset(train_df, method="synonym_replacement", aug_ratio=0.30)
                logger.info("  Augmented training data: %d → %d samples", len(train_df), len(aug_train))
            except Exception as e:
                logger.warning("  Augmentation failed: %s. Using original training data.", e)
                aug_train = train_df
        else:
            logger.info("  W4 augmentation module not found. Using original training data.")
            aug_train = train_df

        w4_model_dir = train_fresh_t5(
            aug_train, val_df, cfg,
            output_suffix="w4_aug",
            experiment_name="T5 + Augmentation (W4 re-train)",
        )
        w4_preds = generate_predictions_t5(
            test_df, model_path=w4_model_dir,
            prefix=cfg["prefix"],
            max_input_len=cfg["max_input_len"],
            max_target_len=cfg["max_target_len"],
        )

    w4_rouge = compute_rouge_scores(w4_preds, test_df["summary"].tolist())
    all_results["T5 + Aug (W4)"] = w4_rouge
    all_predictions["T5 + Aug (W4)"] = w4_preds
    logger.info("  W4 Aug ROUGE: %s", w4_rouge)

    # ══════════════════════════════════════════════════════════════════════
    #  Step 4: Detailed analysis on the best model
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info("  STEP 4: Detailed Analysis")
    logger.info("=" * 70)

    # Determine best model
    best_model_name = max(all_results, key=lambda k: all_results[k]["ROUGE-2"])
    best_preds = all_predictions[best_model_name]
    best_scores = all_results[best_model_name]
    logger.info("  Best model: %s (ROUGE-2: %.2f)", best_model_name, best_scores["ROUGE-2"])

    references = test_df["summary"].tolist()
    dialogues = test_df["dialogue"].tolist()

    # 4a. Per-sample ROUGE
    logger.info("  Computing per-sample ROUGE ...")
    per_sample_rouge = compute_rouge_per_sample(best_preds, references)
    per_sample_rouge.to_csv(str(METRICS_DIR / "per_sample_rouge.csv"), index=False)
    logger.info("  ✅ Per-sample ROUGE saved.")

    # 4b. BERTScore
    bertscore = {"BERTScore-P": 0.0, "BERTScore-R": 0.0, "BERTScore-F1": 0.0}
    if not args.fast and not args.skip_bertscore:
        logger.info("  Computing BERTScore ...")
        bertscore = compute_bertscore(best_preds, references)
        logger.info("  BERTScore: %s", bertscore)
    else:
        logger.info("  Skipping BERTScore (fast mode or --skip-bertscore)")

    # 4c. Length analysis
    logger.info("  Computing length statistics ...")
    length_stats = compute_length_stats(best_preds, references, dialogues)
    logger.info("  Length stats: %s", length_stats)

    # 4d. Error analysis
    logger.info("  Categorizing errors ...")
    error_df = categorize_errors(best_preds, references, dialogues)
    error_counts = summarize_errors(error_df)
    error_df.to_csv(str(METRICS_DIR / "error_analysis.csv"), index=False)
    logger.info("  Error counts: %s", error_counts)

    # 4e. Qualitative examples
    logger.info("  Selecting qualitative examples ...")
    qual_examples = select_qualitative_examples(
        best_preds, references, dialogues, per_sample_rouge, n=5
    )
    for category, df in qual_examples.items():
        df.to_csv(str(METRICS_DIR / f"qualitative_{category}.csv"), index=False)
    logger.info("  ✅ Qualitative examples saved.")

    # 4f. Bootstrap significance test (W4 vs W3)
    logger.info("  Running bootstrap significance test ...")
    w3_per_sample = compute_rouge_per_sample(
        all_predictions.get("T5-small (W3)", w3_preds), references
    )
    w4_per_sample = compute_rouge_per_sample(
        all_predictions.get("T5 + Aug (W4)", w4_preds), references
    )

    bootstrap_result = bootstrap_significance(
        w3_per_sample["ROUGE-2"].tolist(),
        w4_per_sample["ROUGE-2"].tolist(),
        n_bootstrap=args.n_bootstrap,
    )
    logger.info("  Bootstrap result (W4 vs W3): %s", bootstrap_result)

    # ══════════════════════════════════════════════════════════════════════
    #  Step 5: Build tables & save results
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info("  STEP 5: Building Tables & Saving Results")
    logger.info("=" * 70)

    # Cross-week comparison table
    cross_week_df = build_cross_week_table(all_results)
    cross_week_df.to_csv(str(METRICS_DIR / "cross_week_comparison.csv"), index=False)

    # Full evaluation summary
    summary = {
        "week": 5,
        "fast_mode": fast,
        "device": device,
        "test_samples": len(test_df),
        "best_model": best_model_name,
        "results": all_results,
        "bertscore": bertscore,
        "length_stats": length_stats,
        "error_counts": error_counts,
        "bootstrap_w4_vs_w3": bootstrap_result,
        "total_time_s": round(time.time() - t_total_start),
    }
    with open(str(METRICS_DIR / "week5_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Print summary table
    print("\n" + "=" * 90)
    print("  WEEK 5 — CROSS-WEEK COMPARISON")
    print("=" * 90)
    print(cross_week_df.to_string(index=False))
    print("=" * 90)

    print("\n  Best model:", best_model_name)
    print("  ROUGE-1: {:.2f} | ROUGE-2: {:.2f} | ROUGE-L: {:.2f}".format(
        best_scores["ROUGE-1"], best_scores["ROUGE-2"], best_scores["ROUGE-L"]
    ))
    if bertscore["BERTScore-F1"] > 0:
        print("  BERTScore-F1: {:.2f}".format(bertscore["BERTScore-F1"]))
    print("  Bootstrap (W4 vs W3): mean_diff={:.4f}, p={:.4f}, significant={}".format(
        bootstrap_result["mean_diff"], bootstrap_result["p_value"],
        bootstrap_result["significant_at_005"],
    ))
    print("=" * 90)

    # ══════════════════════════════════════════════════════════════════════
    #  Step 6: Generate plots
    # ══════════════════════════════════════════════════════════════════════
    logger.info("\n" + "=" * 70)
    logger.info("  STEP 6: Generating Plots")
    logger.info("=" * 70)

    try:
        # 1. Cross-week comparison bar chart
        plot_cross_week_comparison(cross_week_df, PLOTS_DIR)
        logger.info("  ✅ Cross-week comparison chart")

        # 2. ROUGE distribution
        plot_rouge_distribution(per_sample_rouge, PLOTS_DIR, model_name=best_model_name)
        logger.info("  ✅ ROUGE distribution plot")

        # 3. Error breakdown
        plot_error_breakdown(error_counts, PLOTS_DIR)
        logger.info("  ✅ Error breakdown chart")

        # 4. Length analysis
        pred_lens = [len(p.split()) for p in best_preds]
        ref_lens = [len(r.split()) for r in references]
        plot_length_analysis(pred_lens, ref_lens, PLOTS_DIR)
        logger.info("  ✅ Length analysis plot")

        # 5. Radar chart
        radar_data = {}
        for model_name, scores in all_results.items():
            radar_data[model_name] = {**scores}
        if bertscore["BERTScore-F1"] > 0:
            radar_data[best_model_name]["BERTScore-F1"] = bertscore["BERTScore-F1"]
        plot_radar_chart(radar_data, PLOTS_DIR)
        logger.info("  ✅ Radar chart")

        # 6. Bootstrap CI plot
        comparisons = [
            {
                "label": "W4 Aug vs W3 Baseline (ROUGE-2)",
                **bootstrap_result,
            }
        ]
        # Also compare W3 vs W1
        lead3_per_sample = compute_rouge_per_sample(lead3_preds, references)
        w3_vs_w1 = bootstrap_significance(
            lead3_per_sample["ROUGE-2"].tolist(),
            w3_per_sample["ROUGE-2"].tolist(),
            n_bootstrap=args.n_bootstrap,
        )
        comparisons.append({
            "label": "W3 T5 vs W1 Lead-3 (ROUGE-2)",
            **w3_vs_w1,
        })
        plot_bootstrap_ci(comparisons, PLOTS_DIR)
        logger.info("  ✅ Bootstrap CI plot")

        # 7. Summary dashboard
        plot_summary_dashboard(
            best_model_name, best_scores,
            WEEK1_BASELINES["Lead-3 (W1)"],
            error_counts, length_stats, PLOTS_DIR,
        )
        logger.info("  ✅ Summary dashboard")

    except Exception as e:
        logger.warning("  Plot generation failed: %s", e)
        import traceback
        traceback.print_exc()

    # ── Final summary ────────────────────────────────────────────────────────
    total_min = round((time.time() - t_total_start) / 60, 1)
    logger.info("")
    logger.info("=" * 70)
    logger.info("  ✅ WEEK 5 COMPLETE")
    logger.info("  Total time:   %.1f minutes", total_min)
    logger.info("  Best model:   %s", best_model_name)
    logger.info("  Results:      %s", METRICS_DIR)
    logger.info("  Plots:        %s", PLOTS_DIR)
    logger.info("  Log:          %s", LOG_FILE)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
