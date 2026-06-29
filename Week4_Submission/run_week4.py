"""
run_week4.py
============
Week 4 — Data Augmentation Ablation Study for Dialogue Summarization.

Experiments run (in order):
  1. Baseline         — T5-small on original SAMSum training data
  2. Aug 10%          — T5-small + back-translation of 10% of training data
  3. Aug 30%          — T5-small + back-translation of 30% of training data  ← PRIMARY
  4. Aug 50%          — T5-small + back-translation of 50% of training data
  5. Synonym 30%      — T5-small + synonym replacement of 30% of training data

For Colab (GPU): set FAST_RUN=False, all 5 experiments run ~2-3 hours.
For CPU testing:  set FAST_RUN=True, uses 500 train samples, 50 steps.

Usage:
    python run_week4.py                  # Full run (GPU recommended)
    python run_week4.py --fast           # Fast CPU test run
    python run_week4.py --skip-aug       # Skip back-translation (CPU only synonym test)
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
WEEK4_ROOT   = Path(__file__).resolve().parent
PROJECT_ROOT = WEEK4_ROOT.parent
RESULTS_DIR  = WEEK4_ROOT / "results"
METRICS_DIR  = RESULTS_DIR / "metrics"
PLOTS_DIR    = RESULTS_DIR / "plots"
MODELS_DIR   = WEEK4_ROOT / "models"
LOG_DIR      = RESULTS_DIR / "experiment_logs"
DATA_DIR     = PROJECT_ROOT / "data" / "processed"

for d in [RESULTS_DIR, METRICS_DIR, PLOTS_DIR, MODELS_DIR, LOG_DIR]:
    os.makedirs(str(d), exist_ok=True)

# ── Logging ─────────────────────────────────────────────────────────────────
LOG_FILE = LOG_DIR / "week4_run.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(LOG_FILE), mode="w"),
    ],
)
logger = logging.getLogger("week4")

# ── Known baselines (from previous weeks) ───────────────────────────────────
WEEK1_LEAD3 = {"ROUGE-1": 21.87, "ROUGE-2": 8.22, "ROUGE-L": 17.81}
WEEK3_T5    = {"ROUGE-1": 38.65, "ROUGE-2": 15.70, "ROUGE-L": 31.74}  # fast CPU run


# ═══════════════════════════════════════════════════════════════════════════
#  ARGUMENT PARSING
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="Week 4 — Data Augmentation Study")
    parser.add_argument(
        "--fast", action="store_true",
        help="Fast CPU test: 500 train samples, 50 steps per experiment"
    )
    parser.add_argument(
        "--skip-aug", action="store_true",
        help="Skip back-translation experiments (run baseline + synonym only)"
    )
    parser.add_argument(
        "--experiments", nargs="+",
        choices=["baseline", "aug10", "aug30", "aug50", "synonym"],
        default=None,
        help="Run specific experiments only. Default: all."
    )
    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════
#  DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════

def load_data(max_train: int = None):
    """Load SAMSum train/val/test from the project data directory."""

    def _load(split):
        for suffix in ["_preprocessed.csv", "_processed.csv", ".csv"]:
            p = DATA_DIR / f"{split}{suffix}"
            if p.exists():
                df = pd.read_csv(p)
                # Normalize column names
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
        raise FileNotFoundError(
            f"No {split} CSV found in {DATA_DIR}. "
            "Run Week 3 data pipeline first, or copy CSVs into data/processed/."
        )

    train_df = _load("train")
    val_df   = _load("validation")
    test_df  = _load("test")

    if max_train:
        train_df = train_df.sample(min(max_train, len(train_df)), random_state=42).reset_index(drop=True)
        logger.info("Using %d training samples (fast mode)", len(train_df))

    logger.info(
        "Data loaded — Train: %d | Val: %d | Test: %d",
        len(train_df), len(val_df), len(test_df),
    )
    return train_df, val_df, test_df


# ═══════════════════════════════════════════════════════════════════════════
#  TOKENIZATION
# ═══════════════════════════════════════════════════════════════════════════

def tokenize_df(df, tokenizer, prefix, max_in, max_tgt):
    """Tokenize a dialogue/summary DataFrame into a HuggingFace Dataset."""
    dataset = Dataset.from_pandas(df[["dialogue", "summary"]].reset_index(drop=True))

    def _tok(batch):
        inputs = [prefix + d for d in batch["dialogue"]]
        model_in = tokenizer(
            inputs,
            max_length=max_in,
            truncation=True,
            padding=False,
        )
        labels = tokenizer(
            text_target=batch["summary"],
            max_length=max_tgt,
            truncation=True,
            padding=False,
        )
        model_in["labels"] = labels["input_ids"]
        return model_in

    return dataset.map(_tok, batched=True, remove_columns=dataset.column_names)


# ═══════════════════════════════════════════════════════════════════════════
#  TRAINING + EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def train_and_evaluate(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
    experiment_name: str,
    output_suffix:   str,
    cfg: dict,
) -> dict:
    """
    Train T5-small on train_df and evaluate on test_df.

    Returns a dict with ROUGE-1, ROUGE-2, ROUGE-L, training time, and train size.
    """
    logger.info("")
    logger.info("=" * 70)
    logger.info("  EXPERIMENT: %s", experiment_name)
    logger.info("  Train size: %d | Device: %s", len(train_df), cfg["device"])
    logger.info("=" * 70)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    model     = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_name"])

    train_ds = tokenize_df(train_df, tokenizer, cfg["prefix"], cfg["max_input_len"], cfg["max_target_len"])
    val_ds   = tokenize_df(val_df,   tokenizer, cfg["prefix"], cfg["max_input_len"], cfg["max_target_len"])
    test_ds  = tokenize_df(test_df,  tokenizer, cfg["prefix"], cfg["max_input_len"], cfg["max_target_len"])

    rouge_metric = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        preds  = np.where(preds  != -100, preds,  tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds  = [p.strip() for p in tokenizer.batch_decode(preds,  skip_special_tokens=True)]
        decoded_labels = [l.strip() for l in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        res = rouge_metric.compute(
            predictions=decoded_preds, references=decoded_labels, use_stemmer=True
        )
        return {
            "rouge1": round(res["rouge1"] * 100, 2),
            "rouge2": round(res["rouge2"] * 100, 2),
            "rougeL": round(res["rougeL"] * 100, 2),
        }

    output_dir = str(MODELS_DIR / f"t5_{output_suffix}")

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

    # Test evaluation
    logger.info("Evaluating on test set (%d samples) ...", len(test_df))
    test_result = trainer.predict(test_ds)
    preds = np.where(
        test_result.predictions != -100,
        test_result.predictions,
        tokenizer.pad_token_id,
    )
    decoded_preds = [p.strip() for p in tokenizer.batch_decode(preds, skip_special_tokens=True)]
    references    = test_df["summary"].tolist()

    res = rouge_metric.compute(
        predictions=decoded_preds, references=references, use_stemmer=True
    )
    scores = {
        "ROUGE-1": round(res["rouge1"] * 100, 2),
        "ROUGE-2": round(res["rouge2"] * 100, 2),
        "ROUGE-L": round(res["rougeL"] * 100, 2),
    }

    logger.info(
        "  R1: %.2f | R2: %.2f | RL: %.2f | Time: %ds | Train size: %d",
        scores["ROUGE-1"], scores["ROUGE-2"], scores["ROUGE-L"],
        train_secs, len(train_df),
    )

    # Save predictions for qualitative analysis
    pred_df = test_df[["dialogue", "summary"]].copy()
    pred_df["prediction"] = decoded_preds
    pred_df["experiment"] = experiment_name
    pred_csv = METRICS_DIR / f"predictions_{output_suffix}.csv"
    pred_df.to_csv(str(pred_csv), index=False)

    return {
        "experiment": experiment_name,
        "train_size": len(train_df),
        **scores,
        "train_time_s": train_secs,
    }


# ═══════════════════════════════════════════════════════════════════════════
#  PLOTS
# ═══════════════════════════════════════════════════════════════════════════

def generate_plots(ablation_df: pd.DataFrame, results: list) -> None:
    """Generate all Week 4 plots from the ablation results."""
    sys.path.insert(0, str(WEEK4_ROOT))
    from src.week4_visualization import (
        plot_ablation_bar,
        plot_aug_ratio_vs_rouge,
        plot_method_comparison,
        plot_cross_week_progression,
    )

    logger.info("\n>>> Generating plots ...")

    # 1. Ablation bar chart
    plot_ablation_bar(ablation_df, plots_dir=PLOTS_DIR)
    logger.info("  ✅ Ablation bar chart saved.")

    # 2. Aug ratio line plot (baseline + aug variants, excluding synonym)
    aug_rows = [r for r in results if "BackTranslation" in r["experiment"] or "Baseline" in r["experiment"]]
    if len(aug_rows) >= 2:
        ratios = []
        for r in aug_rows:
            if "Baseline" in r["experiment"]:
                ratios.append(0.0)
            elif "10%" in r["experiment"]:
                ratios.append(0.10)
            elif "30%" in r["experiment"]:
                ratios.append(0.30)
            elif "50%" in r["experiment"]:
                ratios.append(0.50)
        plot_aug_ratio_vs_rouge(
            ratios,
            [{"ROUGE-1": r["ROUGE-1"], "ROUGE-2": r["ROUGE-2"], "ROUGE-L": r["ROUGE-L"]} for r in aug_rows],
            plots_dir=PLOTS_DIR,
        )
        logger.info("  ✅ Aug ratio vs ROUGE plot saved.")

    # 3. Method comparison
    method_rows = {
        r["experiment"]: {"ROUGE-1": r["ROUGE-1"], "ROUGE-2": r["ROUGE-2"], "ROUGE-L": r["ROUGE-L"]}
        for r in results
        if "Baseline" in r["experiment"] or "30%" in r["experiment"]
    }
    if len(method_rows) >= 2:
        plot_method_comparison(method_rows, plots_dir=PLOTS_DIR)
        logger.info("  ✅ Method comparison plot saved.")

    # 4. Cross-week progression
    progression_rows = [
        {"label": "W1 Lead-3",    "ROUGE-2": WEEK1_LEAD3["ROUGE-2"]},
        {"label": "W3 T5-small",  "ROUGE-2": WEEK3_T5["ROUGE-2"]},
    ]
    best_aug = max(
        [r for r in results if "BackTranslation" in r["experiment"]],
        key=lambda r: r["ROUGE-2"],
        default=None,
    )
    if best_aug:
        progression_rows.append({
            "label": f"W4 {best_aug['experiment']}", "ROUGE-2": best_aug["ROUGE-2"]
        })
    if len(progression_rows) >= 2:
        plot_cross_week_progression(progression_rows, plots_dir=PLOTS_DIR)
        logger.info("  ✅ Cross-week progression plot saved.")


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    t_total_start = time.time()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fast   = args.fast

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

    logger.info("=" * 70)
    logger.info("  WEEK 4 — DATA AUGMENTATION ABLATION STUDY")
    logger.info("  Device: %s | Fast mode: %s", device.upper(), fast)
    logger.info("=" * 70)

    # ── Load data ────────────────────────────────────────────────────────────
    max_train = 500 if fast else None
    train_df, val_df, test_df = load_data(max_train=max_train)

    # ── Augmentation imports ─────────────────────────────────────────────────
    sys.path.insert(0, str(WEEK4_ROOT))
    from src.augmentation import augment_dataset

    # ── Determine which experiments to run ──────────────────────────────────
    all_experiments = ["baseline", "aug10", "aug30", "aug50", "synonym"]
    if args.skip_aug:
        run_experiments = ["baseline", "synonym"]
    elif args.experiments:
        run_experiments = args.experiments
    else:
        run_experiments = all_experiments

    logger.info("Running experiments: %s", run_experiments)

    results = []

    # ── Experiment 1: Baseline ───────────────────────────────────────────────
    if "baseline" in run_experiments:
        r = train_and_evaluate(
            train_df, val_df, test_df,
            "Baseline (no augmentation)", "baseline_w4", cfg,
        )
        results.append(r)

    # ── Experiment 2: Back-Translation 10% ──────────────────────────────────
    if "aug10" in run_experiments:
        logger.info("\n>>> Preparing 10%% back-translation augmentation ...")
        aug10_df = augment_dataset(train_df, method="back_translation", aug_ratio=0.10)
        r = train_and_evaluate(
            aug10_df, val_df, test_df,
            "T5-small + BackTranslation 10%", "aug_bt10", cfg,
        )
        results.append(r)

    # ── Experiment 3: Back-Translation 30% (PRIMARY) ─────────────────────────
    if "aug30" in run_experiments:
        logger.info("\n>>> Preparing 30%% back-translation augmentation ...")
        aug30_df = augment_dataset(train_df, method="back_translation", aug_ratio=0.30)
        r = train_and_evaluate(
            aug30_df, val_df, test_df,
            "T5-small + BackTranslation 30%", "aug_bt30", cfg,
        )
        results.append(r)

    # ── Experiment 4: Back-Translation 50% ──────────────────────────────────
    if "aug50" in run_experiments:
        logger.info("\n>>> Preparing 50%% back-translation augmentation ...")
        aug50_df = augment_dataset(train_df, method="back_translation", aug_ratio=0.50)
        r = train_and_evaluate(
            aug50_df, val_df, test_df,
            "T5-small + BackTranslation 50%", "aug_bt50", cfg,
        )
        results.append(r)

    # ── Experiment 5: Synonym Replacement 30% ────────────────────────────────
    if "synonym" in run_experiments:
        logger.info("\n>>> Preparing 30%% synonym replacement augmentation ...")
        syn30_df = augment_dataset(train_df, method="synonym_replacement", aug_ratio=0.30)
        r = train_and_evaluate(
            syn30_df, val_df, test_df,
            "T5-small + Synonym Replacement 30%", "aug_syn30", cfg,
        )
        results.append(r)

    # ── Build ablation table ─────────────────────────────────────────────────
    rows = [
        {
            "Model":          "Lead-3 Baseline (W1)",
            "ROUGE-1":        WEEK1_LEAD3["ROUGE-1"],
            "ROUGE-2":        WEEK1_LEAD3["ROUGE-2"],
            "ROUGE-L":        WEEK1_LEAD3["ROUGE-L"],
            "Train size":     "N/A",
            "Train time (s)": 0,
            "Notes":          "Rule-based, no ML",
        },
        {
            "Model":          "T5-small (W3 fast run)",
            "ROUGE-1":        WEEK3_T5["ROUGE-1"],
            "ROUGE-2":        WEEK3_T5["ROUGE-2"],
            "ROUGE-L":        WEEK3_T5["ROUGE-L"],
            "Train size":     500,
            "Train time (s)": "~420",
            "Notes":          "Week 3 reference",
        },
    ]
    for r in results:
        rows.append({
            "Model":          r["experiment"],
            "ROUGE-1":        r["ROUGE-1"],
            "ROUGE-2":        r["ROUGE-2"],
            "ROUGE-L":        r["ROUGE-L"],
            "Train size":     r["train_size"],
            "Train time (s)": r["train_time_s"],
            "Notes":          "Week 4",
        })

    ablation_df = pd.DataFrame(rows)
    ablation_csv = METRICS_DIR / "week4_ablation.csv"
    ablation_df.to_csv(str(ablation_csv), index=False)

    # Save summary JSON
    summary = {
        "week": 4,
        "fast_mode": fast,
        "device": device,
        "total_time_s": round(time.time() - t_total_start),
        "experiments_run": run_experiments,
        "results": results,
        "ablation_table_path": str(ablation_csv),
    }
    with open(str(METRICS_DIR / "week4_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ── Print table ───────────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("  WEEK 4 ABLATION STUDY — Data Augmentation Results")
    print("=" * 90)
    print(ablation_df.to_string(index=False))
    print("=" * 90)

    # ── Generate plots ────────────────────────────────────────────────────────
    if results:
        try:
            generate_plots(ablation_df, results)
        except Exception as e:
            logger.warning("Plot generation failed: %s", e)

    # ── Final summary ────────────────────────────────────────────────────────
    total_min = round((time.time() - t_total_start) / 60, 1)
    logger.info("")
    logger.info("=" * 70)
    logger.info("  ✅ WEEK 4 COMPLETE")
    logger.info("  Total time:  %.1f minutes", total_min)
    logger.info("  Results:     %s", METRICS_DIR / "week4_ablation.csv")
    logger.info("  Plots:       %s", PLOTS_DIR)
    logger.info("  Log:         %s", LOG_FILE)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
