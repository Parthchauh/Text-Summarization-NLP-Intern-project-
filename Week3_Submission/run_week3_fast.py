#!/usr/bin/env python
"""
run_week3_fast.py
=================
FAST CPU-optimized Week 3 training pipeline.
Completes in ~10-12 minutes on CPU.

Produces:
- T5-small fine-tuned model
- ROUGE evaluation on test set
- Comparison table with Week 1 baselines
- Training loss curve plot
- 3 qualitative examples
- All CSVs for report
"""

import os
import sys
import time
import json
import logging
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ─────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────
WEEK3_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WEEK3_ROOT.parent
sys.path.insert(0, str(WEEK3_ROOT))

RESULTS_DIR = WEEK3_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR   = RESULTS_DIR / "plots"
LOGS_DIR    = RESULTS_DIR / "experiment_logs"
MODELS_DIR  = WEEK3_ROOT / "models"
DATA_DIR    = PROJECT_ROOT / "data" / "processed"

for d in [RESULTS_DIR, METRICS_DIR, PLOTS_DIR, LOGS_DIR, MODELS_DIR]:
    os.makedirs(str(d), exist_ok=True)

# ─────────────────────────────────────────────────
# FAST CONFIG — optimized for <15 min CPU
# ─────────────────────────────────────────────────
CONFIG = {
    "model_name": "t5-small",           # 60M params, fastest seq2seq transformer
    "train_samples": 500,               # Small but enough to learn summarization patterns
    "eval_samples": 200,                # Enough for statistically meaningful ROUGE
    "test_samples": None,               # Use ALL test samples for fair evaluation
    "max_input_length": 256,            # Halved from 512 — SAMSum avg dialogue is ~120 tokens
    "max_target_length": 64,            # Halved from 128 — SAMSum avg summary is ~25 tokens
    "num_epochs": 1,                    # Single epoch
    "max_steps": 100,                   # Hard cap: 100 steps × ~3s = ~5 min training
    "batch_size": 8,                    # Doubled from 4 — fewer steps, faster
    "learning_rate": 3e-4,              # Standard for T5-small
    "warmup_steps": 10,                 # Minimal warmup for 100 steps
    "weight_decay": 0.01,
    "logging_steps": 10,                # Print every 10 steps
    "eval_steps": 50,                   # Eval at step 50 and 100
    "generation_max_length": 64,
    "generation_num_beams": 4,
    "prefix": "summarize: ",            # Required prefix for T5
    "seed": 42,
}

# ─────────────────────────────────────────────────
# WEEK 1 BASELINE RESULTS (from previous work)
# ─────────────────────────────────────────────────
WEEK1_BASELINES = {
    "First Sentence (W1)":   {"ROUGE-1": 15.49, "ROUGE-2": 5.21, "ROUGE-L": 13.19},
    "Last Sentence (W1)":    {"ROUGE-1": 10.08, "ROUGE-2": 3.57, "ROUGE-L": 8.98},
    "Longest Sentence (W1)": {"ROUGE-1": 19.22, "ROUGE-2": 6.94, "ROUGE-L": 16.20},
    "Lead-3 Sentences (W1)": {"ROUGE-1": 21.87, "ROUGE-2": 8.22, "ROUGE-L": 17.81},
}

# ─────────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────────
fmt = "%(asctime)s | %(levelname)-8s | %(message)s"
handlers = [
    logging.StreamHandler(sys.stdout),
    logging.FileHandler(str(LOGS_DIR / "week3_fast_run.log"), mode="w", encoding="utf-8"),
]
logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
logger = logging.getLogger("week3_fast")


def main():
    total_start = time.time()
    logger.info("=" * 60)
    logger.info("WEEK 3 FAST CPU RUN — T5-small Fine-tuning")
    logger.info("=" * 60)
    logger.info("Config: %s", json.dumps(CONFIG, indent=2, default=str))

    # ─────────────────────────────────────────────
    # STEP 1: Load Data
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 1: Loading SAMSum dataset ...")

    def load_split(split_name):
        """Load a CSV split from data/processed/."""
        for suffix in ["_preprocessed.csv", "_processed.csv", ".csv"]:
            path = DATA_DIR / f"{split_name}{suffix}"
            if path.exists():
                df = pd.read_csv(path)
                # Normalize column names
                col_map = {}
                for c in df.columns:
                    cl = c.lower()
                    if "dialogue" in cl:
                        col_map.setdefault(c, "dialogue")
                    elif "summary" in cl:
                        col_map.setdefault(c, "summary")
                df = df.rename(columns=col_map)
                df["dialogue"] = df["dialogue"].fillna("")
                df["summary"] = df["summary"].fillna("")
                logger.info("  Loaded %s from %s (%d rows)", split_name, path.name, len(df))
                return df
        raise FileNotFoundError(f"No {split_name} CSV in {DATA_DIR}")

    train_df = load_split("train")
    val_df = load_split("validation")
    test_df = load_split("test")

    # Subsample for speed
    if CONFIG["train_samples"] and len(train_df) > CONFIG["train_samples"]:
        train_df = train_df.sample(n=CONFIG["train_samples"], random_state=CONFIG["seed"]).reset_index(drop=True)
        logger.info("  Subsampled train: %d samples", len(train_df))
    if CONFIG["eval_samples"] and len(val_df) > CONFIG["eval_samples"]:
        val_df = val_df.sample(n=CONFIG["eval_samples"], random_state=CONFIG["seed"]).reset_index(drop=True)
        logger.info("  Subsampled val: %d samples", len(val_df))

    # ─────────────────────────────────────────────
    # STEP 2: Load Model & Tokenizer
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 2: Loading T5-small model and tokenizer ...")

    import torch
    from transformers import (
        AutoTokenizer, AutoModelForSeq2SeqLM,
        Seq2SeqTrainer, Seq2SeqTrainingArguments,
        DataCollatorForSeq2Seq,
    )
    from datasets import Dataset
    import evaluate

    tokenizer = AutoTokenizer.from_pretrained(CONFIG["model_name"])
    model = AutoModelForSeq2SeqLM.from_pretrained(CONFIG["model_name"])
    logger.info("  Model loaded: %s (%.1fM params)",
                CONFIG["model_name"],
                sum(p.numel() for p in model.parameters()) / 1e6)

    # ─────────────────────────────────────────────
    # STEP 3: Tokenize
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 3: Tokenizing datasets ...")

    prefix = CONFIG["prefix"]
    max_in = CONFIG["max_input_length"]
    max_tgt = CONFIG["max_target_length"]

    def tokenize_df(df):
        dataset = Dataset.from_pandas(df[["dialogue", "summary"]].reset_index(drop=True))
        def _tok(examples):
            inputs = [prefix + d for d in examples["dialogue"]]
            model_inputs = tokenizer(inputs, max_length=max_in, truncation=True, padding=False)
            labels = tokenizer(text_target=examples["summary"], max_length=max_tgt, truncation=True, padding=False)
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs
        return dataset.map(_tok, batched=True, remove_columns=dataset.column_names, desc="Tokenizing")

    train_dataset = tokenize_df(train_df)
    val_dataset = tokenize_df(val_df)
    test_dataset = tokenize_df(test_df)

    logger.info("  Train=%d, Val=%d, Test=%d tokens ready",
                len(train_dataset), len(val_dataset), len(test_dataset))

    # ─────────────────────────────────────────────
    # STEP 4: Setup Metrics
    # ─────────────────────────────────────────────
    rouge_metric = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        # Replace -100 in predictions (padding) with pad_token_id before decoding
        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_preds = [p.strip() for p in decoded_preds]
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_labels = [l.strip() for l in decoded_labels]
        results = rouge_metric.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
        return {
            "rouge1": round(results["rouge1"] * 100, 2),
            "rouge2": round(results["rouge2"] * 100, 2),
            "rougeL": round(results["rougeL"] * 100, 2),
        }

    # ─────────────────────────────────────────────
    # STEP 5: Train (or load from cache)
    # ─────────────────────────────────────────────
    output_dir = str(MODELS_DIR / "t5_small_fast")
    model_config_file = Path(output_dir) / "config.json"

    if model_config_file.exists():
        # ── Load saved model — skip retraining ──
        logger.info("\n>>> STEP 4: Loading saved model from %s (skipping retraining) ...", output_dir)
        tokenizer = AutoTokenizer.from_pretrained(output_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(output_dir)
        trainer = None
        train_elapsed = 0.0
        logger.info("  ✅ Saved model loaded.")
    else:
        logger.info("\n>>> STEP 4: Starting training ...")

        training_args = Seq2SeqTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=CONFIG["num_epochs"],
            max_steps=CONFIG["max_steps"],               # Hard cap
            per_device_train_batch_size=CONFIG["batch_size"],
            per_device_eval_batch_size=CONFIG["batch_size"],
            warmup_steps=CONFIG["warmup_steps"],
            weight_decay=CONFIG["weight_decay"],
            learning_rate=CONFIG["learning_rate"],
            eval_strategy="steps",
            eval_steps=CONFIG["eval_steps"],
            save_strategy="steps",
            save_steps=CONFIG["eval_steps"],
            load_best_model_at_end=True,
            metric_for_best_model="rouge2",
            greater_is_better=True,
            predict_with_generate=True,
            generation_max_length=CONFIG["generation_max_length"],
            generation_num_beams=CONFIG["generation_num_beams"],
            fp16=False,                                   # CPU only
            logging_steps=CONFIG["logging_steps"],
            report_to="none",
            seed=CONFIG["seed"],
            save_total_limit=2,
            disable_tqdm=False,
        )

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model, padding=True, label_pad_token_id=-100,
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )

        logger.info("  Max steps: %d | Batch size: %d | LR: %s",
                    CONFIG["max_steps"], CONFIG["batch_size"], CONFIG["learning_rate"])

        train_start = time.time()
        train_result = trainer.train()
        train_elapsed = time.time() - train_start

        logger.info("  ✅ Training complete in %.1f seconds (%.1f minutes)",
                    train_elapsed, train_elapsed / 60)

        # Save model
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        logger.info("  Model saved to %s", output_dir)

    # ─────────────────────────────────────────────
    # STEP 6: Extract Training History
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 5: Extracting training history ...")

    train_losses = []
    eval_results = []
    if trainer is not None:
        history = trainer.state.log_history
        for entry in history:
            if "loss" in entry and "eval_loss" not in entry:
                train_losses.append({"step": entry.get("step", 0), "loss": entry["loss"]})
            if "eval_loss" in entry:
                eval_results.append(entry)

    # Load from saved CSV if available
    log_csv = METRICS_DIR / "t5_small_training_log.csv"
    if not train_losses and log_csv.exists():
        train_loss_df = pd.read_csv(str(log_csv))
        logger.info("  Loaded existing training log: %d entries", len(train_loss_df))
    else:
        train_loss_df = pd.DataFrame(train_losses)
        train_loss_df.to_csv(str(log_csv), index=False)
        logger.info("  Training log: %d entries saved", len(train_losses))

    # ─────────────────────────────────────────────
    # STEP 7: Evaluate on Test Set
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 6: Evaluating on test set (%d samples) ...", len(test_dataset))

    # Generate predictions directly with model.generate() — no beam overhead from Trainer
    model.eval()
    device = torch.device("cpu")
    model = model.to(device)

    prefix = CONFIG["prefix"]
    test_dialogues_list = test_df["dialogue"].tolist()
    test_predictions = []
    gen_batch_size = 16  # Larger batches, greedy decoding for speed

    eval_start = time.time()
    logger.info("  Generating summaries (greedy, batch=16) ...")
    with torch.no_grad():
        for i in range(0, len(test_dialogues_list), gen_batch_size):
            batch_texts = [prefix + d for d in test_dialogues_list[i:i+gen_batch_size]]
            inputs = tokenizer(
                batch_texts, max_length=CONFIG["max_input_length"],
                truncation=True, padding=True, return_tensors="pt"
            ).to(device)
            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=CONFIG["generation_max_length"],
                # Greedy — no beam search — much faster on CPU
            )
            decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            test_predictions.extend([s.strip() for s in decoded])
            if (i // gen_batch_size) % 5 == 0:
                logger.info("  Progress: %d/%d samples", min(i+gen_batch_size, len(test_dialogues_list)), len(test_dialogues_list))
    eval_elapsed = time.time() - eval_start

    test_references = test_df["summary"].tolist()

    # Compute ROUGE
    rouge_results = rouge_metric.compute(
        predictions=test_predictions, references=test_references, use_stemmer=True,
    )
    t5_scores = {
        "ROUGE-1": round(rouge_results["rouge1"] * 100, 2),
        "ROUGE-2": round(rouge_results["rouge2"] * 100, 2),
        "ROUGE-L": round(rouge_results["rougeL"] * 100, 2),
    }

    logger.info("  ✅ Test ROUGE — R1: %.2f | R2: %.2f | RL: %.2f",
                t5_scores["ROUGE-1"], t5_scores["ROUGE-2"], t5_scores["ROUGE-L"])
    logger.info("  Evaluation took %.1f seconds", eval_elapsed)

    # ─────────────────────────────────────────────
    # STEP 8: Comparison Table
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 7: Building comparison table ...")

    rows = []
    for name, scores in WEEK1_BASELINES.items():
        rows.append({"Model": name, "Week": "W1", **scores, "Notes": "Rule-based"})

    rows.append({
        "Model": "T5-small fine-tuned (W3)",
        "Week": "W3",
        **t5_scores,
        "Notes": f"Transformer, {CONFIG['max_steps']} steps, {CONFIG['train_samples']} samples",
    })

    # Best baseline for improvement calc
    best_baseline = WEEK1_BASELINES["Lead-3 Sentences (W1)"]
    improvement = {
        "Model": "Improvement over Lead-3",
        "Week": "",
        "ROUGE-1": round(t5_scores["ROUGE-1"] - best_baseline["ROUGE-1"], 2),
        "ROUGE-2": round(t5_scores["ROUGE-2"] - best_baseline["ROUGE-2"], 2),
        "ROUGE-L": round(t5_scores["ROUGE-L"] - best_baseline["ROUGE-L"], 2),
        "Notes": "Delta",
    }
    rows.append(improvement)

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(str(METRICS_DIR / "week3_results.csv"), index=False)
    comparison_df.to_csv(str(METRICS_DIR / "full_comparison_w1_w2_w3.csv"), index=False)

    # Print pretty table
    print("\n" + "=" * 75)
    print("  WEEK 3 RESULTS — Comparison Table")
    print("=" * 75)
    print(f"  {'Model':<30} {'ROUGE-1':>8} {'ROUGE-2':>8} {'ROUGE-L':>8}")
    print("  " + "-" * 58)
    for _, row in comparison_df.iterrows():
        r1 = row["ROUGE-1"]
        r2 = row["ROUGE-2"]
        rl = row["ROUGE-L"]
        prefix_str = "  " if row.get("Notes") != "Delta" else "  "
        sign = "+" if row.get("Notes") == "Delta" and r1 > 0 else ""
        print(f"  {row['Model']:<30} {sign}{r1:>7.2f} {sign}{r2:>7.2f} {sign}{rl:>7.2f}")
    print("=" * 75)

    # ─────────────────────────────────────────────
    # STEP 9: Training Loss Curve Plot
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 8: Generating training loss curve plot ...")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)

    if not train_loss_df.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(train_loss_df["step"], train_loss_df["loss"], "o-",
                color="#E53935", linewidth=2, markersize=5, label="Train Loss")

        # Add eval points if available
        if eval_results:
            eval_steps_list = [e.get("step", 0) for e in eval_results]
            eval_losses = [e.get("eval_loss", None) for e in eval_results]
            eval_losses = [l for l in eval_losses if l is not None]
            if eval_losses:
                ax.plot(eval_steps_list[:len(eval_losses)], eval_losses, "s--",
                        color="#EF5350", linewidth=2, markersize=6, alpha=0.7, label="Val Loss")

        ax.set_xlabel("Training Step", fontsize=12, fontweight="bold")
        ax.set_ylabel("Loss", fontsize=12, fontweight="bold")
        ax.set_title("T5-small — Training Loss Curve (Fast CPU Run)", fontsize=14, fontweight="bold", pad=12)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)
        fig.tight_layout()

        plot_path = str(PLOTS_DIR / "t5_small_training_curve.png")
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Training curve saved: %s", plot_path)

    # ─────────────────────────────────────────────
    # STEP 10: ROUGE Progression Bar Chart
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 9: Generating ROUGE progression chart ...")

    fig, ax = plt.subplots(figsize=(10, 6))
    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    models_to_plot = ["Lead-3 Sentences (W1)", "T5-small fine-tuned (W3)"]
    palette = ["#9E9E9E", "#2196F3"]

    x = np.arange(len(metrics))
    width = 0.35
    for i, model_name in enumerate(models_to_plot):
        row = comparison_df[comparison_df["Model"] == model_name].iloc[0]
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + i * width - width / 2, vals, width, label=model_name,
                      color=palette[i], edgecolor="gray", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xlabel("Metric", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score (0-100)", fontsize=12, fontweight="bold")
    ax.set_title("ROUGE Score Progression — Week 1 Baseline → Week 3 Transformer",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=10)
    ax.set_ylim(0, max(t5_scores.values()) + 15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    fig.savefig(str(PLOTS_DIR / "rouge_progression_w1_w2_w3.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("  ROUGE progression plot saved.")

    # ─────────────────────────────────────────────
    # STEP 11: Qualitative Examples
    # ─────────────────────────────────────────────
    logger.info("\n>>> STEP 10: Generating qualitative examples ...")

    # Compute per-sample ROUGE-L using a small random subset (fast)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(test_predictions), size=min(100, len(test_predictions)), replace=False)
    sample_preds = [test_predictions[i] for i in sample_idx]
    sample_refs  = [test_references[i]  for i in sample_idx]

    # Batch compute ROUGE for the subset
    per_sample_rougeL = np.zeros(len(test_predictions))
    for j, (pred, ref) in enumerate(zip(sample_preds, sample_refs)):
        try:
            result = rouge_metric.compute(predictions=[pred], references=[ref])
            per_sample_rougeL[sample_idx[j]] = result["rougeL"] * 100
        except Exception:
            per_sample_rougeL[sample_idx[j]] = 0.0

    sorted_indices = np.argsort(per_sample_rougeL)
    # Pick 2 best + 1 worst = 3 qualitative examples
    good_indices = sorted_indices[-2:][::-1]
    bad_indices = sorted_indices[:1]
    selected = list(good_indices) + list(bad_indices)

    test_dialogues = test_df["dialogue"].tolist()

    qual_lines = ["=" * 100, "QUALITATIVE EXAMPLES — T5-small Fine-tuned (Fast CPU Run)", "=" * 100, ""]
    qual_data = []

    for rank, idx in enumerate(selected):
        tag = "✅ GOOD" if rank < 2 else "❌ FAILURE"
        rl_score = per_sample_rougeL[idx]

        # Compute full ROUGE for this example
        ex_rouge = rouge_metric.compute(
            predictions=[test_predictions[idx]],
            references=[test_references[idx]],
            use_stemmer=True,
        )

        qual_lines.append(f"--- Example {rank+1} ({tag}) | ROUGE-L: {rl_score:.1f} ---")
        qual_lines.append(f"DIALOGUE:\n{test_dialogues[idx][:500]}")
        qual_lines.append(f"\nGOLD SUMMARY: {test_references[idx]}")
        qual_lines.append(f"T5 OUTPUT:    {test_predictions[idx]}")
        qual_lines.append(f"ROUGE — R1: {ex_rouge['rouge1']*100:.1f} | R2: {ex_rouge['rouge2']*100:.1f} | RL: {ex_rouge['rougeL']*100:.1f}")
        qual_lines.append("")

        qual_data.append({
            "Example": rank + 1,
            "Type": "Good" if rank < 2 else "Failure",
            "ROUGE-L": round(rl_score, 1),
            "Dialogue_snippet": test_dialogues[idx][:200],
            "Gold_Summary": test_references[idx],
            "T5_Output": test_predictions[idx],
        })

    # Save text
    with open(str(PLOTS_DIR / "qualitative_examples.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(qual_lines))

    # Save CSV
    pd.DataFrame(qual_data).to_csv(str(METRICS_DIR / "qualitative_examples.csv"), index=False)

    # Print qualitative examples
    print("\n" + "\n".join(qual_lines))

    # ─────────────────────────────────────────────
    # STEP 12: Qualitative Examples Plot (table figure)
    # ─────────────────────────────────────────────
    import textwrap

    fig, ax = plt.subplots(figsize=(16, max(4, len(selected) * 2.0)))
    ax.axis("off")

    headers = ["#", "Type", "ROUGE-L", "Gold Summary", "T5 Output"]
    cell_text = []
    for rank, idx in enumerate(selected):
        tag = "GOOD" if rank < 2 else "FAIL"
        cell_text.append([
            str(rank + 1),
            tag,
            f"{per_sample_rougeL[idx]:.1f}",
            textwrap.shorten(test_references[idx], width=60, placeholder="..."),
            textwrap.shorten(test_predictions[idx], width=60, placeholder="..."),
        ])

    table = ax.table(
        cellText=cell_text, colLabels=headers,
        cellLoc="left", loc="center",
        colWidths=[0.04, 0.06, 0.08, 0.41, 0.41],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.8)

    # Style header
    for j in range(len(headers)):
        cell = table[0, j]
        cell.set_facecolor("#2196F3")
        cell.set_text_props(color="white", fontweight="bold")

    # Color rows
    for i in range(len(cell_text)):
        color = "#E8F5E9" if i < 2 else "#FFEBEE"
        for j in range(len(headers)):
            table[i + 1, j].set_facecolor(color)

    plt.title("Qualitative Examples — Best & Worst T5-small Predictions",
              fontsize=13, fontweight="bold", pad=20)
    fig.tight_layout()
    fig.savefig(str(PLOTS_DIR / "qualitative_examples.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Qualitative examples saved (text + plot).")

    # ─────────────────────────────────────────────
    # FINAL SUMMARY
    # ─────────────────────────────────────────────
    total_elapsed = time.time() - total_start

    print("\n" + "=" * 75)
    print("  ✅ WEEK 3 FAST RUN COMPLETE")
    print("=" * 75)
    print(f"  Total time:     {total_elapsed:.0f} seconds ({total_elapsed/60:.1f} minutes)")
    print(f"  Training time:  {train_elapsed:.0f} seconds ({train_elapsed/60:.1f} minutes)")
    print(f"  Eval time:      {eval_elapsed:.0f} seconds ({eval_elapsed/60:.1f} minutes)")
    print(f"  Model:          {CONFIG['model_name']}")
    print(f"  Train samples:  {CONFIG['train_samples']}")
    print(f"  Max steps:      {CONFIG['max_steps']}")
    print(f"  Test ROUGE-1:   {t5_scores['ROUGE-1']:.2f}")
    print(f"  Test ROUGE-2:   {t5_scores['ROUGE-2']:.2f}")
    print(f"  Test ROUGE-L:   {t5_scores['ROUGE-L']:.2f}")
    print(f"  Improvement over Lead-3 (ROUGE-2): {improvement['ROUGE-2']:+.2f}")
    print("=" * 75)

    # Save summary JSON
    summary = {
        "config": CONFIG,
        "results": t5_scores,
        "baselines": WEEK1_BASELINES,
        "improvement_over_lead3": {
            "ROUGE-1": improvement["ROUGE-1"],
            "ROUGE-2": improvement["ROUGE-2"],
            "ROUGE-L": improvement["ROUGE-L"],
        },
        "timing": {
            "total_seconds": round(total_elapsed, 1),
            "training_seconds": round(train_elapsed, 1),
            "eval_seconds": round(eval_elapsed, 1),
        },
    }
    with open(str(METRICS_DIR / "week3_fast_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("All outputs saved to: %s", RESULTS_DIR)
    logger.info("✅ run_week3_fast.py finished successfully")

    return t5_scores


if __name__ == "__main__":
    main()
