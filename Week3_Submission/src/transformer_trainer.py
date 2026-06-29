"""
transformer_trainer.py
======================
High-level trainer class for seq2seq transformer fine-tuning.

Wraps HuggingFace Seq2SeqTrainer with project-specific defaults
for BART and T5 on the SAMSum dataset.
"""

import os
import sys
import time
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from .data_pipeline import (
    load_samsum_splits,
    df_to_hf_dataset,
    get_data_collator,
    decode_predictions,
)
from .week3_metrics import compute_rouge, make_compute_metrics_fn

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
WEEK3_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = WEEK3_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PLOTS_DIR = RESULTS_DIR / "plots"
LOGS_DIR = RESULTS_DIR / "experiment_logs"
MODELS_DIR = WEEK3_ROOT / "models"


class TransformerTrainer:
    """
    End-to-end transformer fine-tuning pipeline for dialogue summarisation.

    Parameters
    ----------
    model_name : str
        HuggingFace model hub name, e.g. 'facebook/bart-base' or 't5-small'.
    output_dir : str
        Directory to save model checkpoints.
    config : dict
        Training hyperparameters (overrides defaults).

    Usage
    -----
    >>> trainer = TransformerTrainer("facebook/bart-base", "models/bart_finetuned")
    >>> trainer.load_data()
    >>> trainer.tokenize_dataset()
    >>> trainer.train()
    >>> results = trainer.evaluate()
    >>> trainer.save_results()
    """

    # Default training configs per model family
    DEFAULT_CONFIGS = {
        "facebook/bart-base": {
            "num_train_epochs": 1,
            "learning_rate": 5e-5,
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 4,
            "warmup_steps": 200,
            "weight_decay": 0.01,
            "generation_max_length": 128,
            "generation_num_beams": 4,
            "logging_steps": 50,
            "max_input_len": 512,
            "max_target_len": 128,
            "prefix": "",
            "max_train_samples": None,  # None = use all; set to int for CPU
            "max_eval_samples": None,
        },
        "t5-small": {
            "num_train_epochs": 1,
            "learning_rate": 3e-4,
            "per_device_train_batch_size": 4,
            "per_device_eval_batch_size": 4,
            "warmup_steps": 200,
            "weight_decay": 0.01,
            "generation_max_length": 128,
            "generation_num_beams": 4,
            "logging_steps": 50,
            "max_input_len": 512,
            "max_target_len": 128,
            "prefix": "summarize: ",
            "max_train_samples": None,
            "max_eval_samples": None,
        },
    }

    # CPU-friendly overrides (auto-applied when CUDA unavailable)
    CPU_OVERRIDES = {
        "facebook/bart-base": {
            "num_train_epochs": 1,
            "max_train_samples": 2000,
            "max_eval_samples": 500,
            "warmup_steps": 50,
            "logging_steps": 25,
        },
        "t5-small": {
            "num_train_epochs": 1,
            "max_train_samples": 2000,
            "max_eval_samples": 500,
            "warmup_steps": 50,
            "logging_steps": 25,
        },
    }

    def __init__(
        self,
        model_name: str = "facebook/bart-base",
        output_dir: str = None,
        config: dict = None,
    ):
        self.model_name = model_name
        self.output_dir = output_dir or str(
            MODELS_DIR / model_name.split("/")[-1].replace("-", "_") + "_finetuned"
        )

        # Merge defaults with user config
        defaults = self.DEFAULT_CONFIGS.get(model_name, self.DEFAULT_CONFIGS["t5-small"]).copy()

        # Auto-apply CPU overrides if no CUDA
        if not torch.cuda.is_available():
            cpu_ov = self.CPU_OVERRIDES.get(model_name, {})
            defaults.update(cpu_ov)
            logger.info("CPU detected — applying CPU overrides: %s", cpu_ov)

        if config:
            defaults.update(config)
        self.config = defaults

        # Will be set by load_data / tokenize
        self.tokenizer = None
        self.model = None
        self.train_df = None
        self.val_df = None
        self.test_df = None
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self._trainer = None
        self._train_history = []

        logger.info("TransformerTrainer initialized: model=%s, output=%s",
                     model_name, self.output_dir)

    # ------------------------------------------------------------------
    #  Data loading
    # ------------------------------------------------------------------

    def load_data(self, train_path=None, val_path=None, test_path=None):
        """Load SAMSum train/val/test splits."""
        if train_path and val_path and test_path:
            self.train_df = pd.read_csv(train_path)
            self.val_df = pd.read_csv(val_path)
            self.test_df = pd.read_csv(test_path)
        else:
            self.train_df, self.val_df, self.test_df = load_samsum_splits()

        logger.info(
            "Data loaded: train=%d, val=%d, test=%d",
            len(self.train_df), len(self.val_df), len(self.test_df),
        )

    # ------------------------------------------------------------------
    #  Tokenization
    # ------------------------------------------------------------------

    def tokenize_dataset(self):
        """Load tokenizer, model, and tokenize all splits."""
        logger.info("Loading tokenizer and model: %s ...", self.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

        prefix = self.config.get("prefix", "")
        max_in = self.config["max_input_len"]
        max_tgt = self.config["max_target_len"]

        logger.info("Tokenizing datasets (max_input=%d, max_target=%d, prefix='%s') ...",
                     max_in, max_tgt, prefix)

        # Subsample if configured (CPU-friendly)
        train_df = self.train_df
        val_df = self.val_df
        max_train = self.config.get("max_train_samples")
        max_eval = self.config.get("max_eval_samples")

        if max_train and len(train_df) > max_train:
            train_df = train_df.sample(n=max_train, random_state=RANDOM_SEED).reset_index(drop=True)
            logger.info("Subsampled training data: %d → %d", len(self.train_df), len(train_df))
        if max_eval and len(val_df) > max_eval:
            val_df = val_df.sample(n=max_eval, random_state=RANDOM_SEED).reset_index(drop=True)
            logger.info("Subsampled validation data: %d → %d", len(self.val_df), len(val_df))

        self.train_dataset = df_to_hf_dataset(
            train_df, self.tokenizer, max_in, max_tgt, prefix
        )
        self.val_dataset = df_to_hf_dataset(
            val_df, self.tokenizer, max_in, max_tgt, prefix
        )
        self.test_dataset = df_to_hf_dataset(
            self.test_df, self.tokenizer, max_in, max_tgt, prefix
        )

        logger.info(
            "Tokenization complete. Train=%d, Val=%d, Test=%d",
            len(self.train_dataset), len(self.val_dataset), len(self.test_dataset),
        )

    # ------------------------------------------------------------------
    #  Training
    # ------------------------------------------------------------------

    def train(self):
        """Fine-tune the model using Seq2SeqTrainer."""
        os.makedirs(self.output_dir, exist_ok=True)
        use_fp16 = torch.cuda.is_available()

        training_args = Seq2SeqTrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.config["num_train_epochs"],
            per_device_train_batch_size=self.config["per_device_train_batch_size"],
            per_device_eval_batch_size=self.config["per_device_eval_batch_size"],
            warmup_steps=self.config["warmup_steps"],
            weight_decay=self.config["weight_decay"],
            learning_rate=self.config["learning_rate"],
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="rouge2",
            greater_is_better=True,
            predict_with_generate=True,
            generation_max_length=self.config["generation_max_length"],
            generation_num_beams=self.config["generation_num_beams"],
            fp16=use_fp16,
            logging_steps=self.config["logging_steps"],
            report_to="none",
            seed=RANDOM_SEED,
            save_total_limit=2,
            disable_tqdm=False,
        )

        data_collator = get_data_collator(self.tokenizer, self.model)
        compute_metrics_fn = make_compute_metrics_fn(self.tokenizer)

        self._trainer = Seq2SeqTrainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            processing_class=self.tokenizer,
            data_collator=data_collator,
            compute_metrics=compute_metrics_fn,
        )

        logger.info("=" * 60)
        logger.info("Starting training: %s", self.model_name)
        logger.info("  Epochs: %d", self.config["num_train_epochs"])
        logger.info("  Batch size: %d", self.config["per_device_train_batch_size"])
        logger.info("  Learning rate: %s", self.config["learning_rate"])
        logger.info("  FP16: %s", use_fp16)
        logger.info("=" * 60)

        t0 = time.time()
        train_result = self._trainer.train()
        elapsed = time.time() - t0

        logger.info("Training complete in %.1f seconds (%.1f minutes)",
                     elapsed, elapsed / 60)

        # Extract training history
        self._train_history = self._extract_training_history()

        # Save model and tokenizer
        self._trainer.save_model(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        logger.info("Model saved to %s", self.output_dir)

        return self._trainer

    def _extract_training_history(self) -> list:
        """Extract per-epoch metrics from trainer log history."""
        if self._trainer is None:
            return []

        history = self._trainer.state.log_history
        epochs = {}
        for entry in history:
            epoch = entry.get("epoch")
            if epoch is None:
                continue
            epoch_key = int(round(epoch))
            if epoch_key not in epochs:
                epochs[epoch_key] = {}
            epochs[epoch_key].update(entry)

        rows = []
        for ep in sorted(epochs.keys()):
            d = epochs[ep]
            rows.append({
                "epoch": ep,
                "train_loss": d.get("loss", d.get("train_loss")),
                "eval_loss": d.get("eval_loss"),
                "rouge1": d.get("eval_rouge1"),
                "rouge2": d.get("eval_rouge2"),
                "rougeL": d.get("eval_rougeL"),
            })
        return rows

    # ------------------------------------------------------------------
    #  Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, split: str = "test") -> Dict[str, float]:
        """
        Evaluate the model on a split and return ROUGE scores.

        Parameters
        ----------
        split : str
            One of 'test', 'validation', 'train'.

        Returns
        -------
        dict with rouge1, rouge2, rougeL.
        """
        dataset_map = {
            "test": (self.test_dataset, self.test_df),
            "validation": (self.val_dataset, self.val_df),
            "train": (self.train_dataset, self.train_df),
        }
        dataset, df = dataset_map[split]

        if self._trainer is not None:
            logger.info("Evaluating on %s split (%d samples) ...", split, len(dataset))
            result = self._trainer.predict(dataset)
            predictions = decode_predictions(result.predictions, self.tokenizer)
        else:
            logger.info("No trainer; generating summaries manually ...")
            predictions = self.generate_summaries(
                df["dialogue"].tolist(), strategy="beam4"
            )

        references = df["summary"].tolist()
        scores = compute_rouge(predictions, references)
        logger.info(
            "%s results — ROUGE-1: %.2f | ROUGE-2: %.2f | ROUGE-L: %.2f",
            split, scores["rouge1"], scores["rouge2"], scores["rougeL"],
        )
        return scores

    # ------------------------------------------------------------------
    #  Generation
    # ------------------------------------------------------------------

    def generate_summaries(
        self,
        dialogues: List[str],
        strategy: str = "beam4",
        batch_size: int = 8,
    ) -> List[str]:
        """
        Generate summaries for a list of dialogues.

        Parameters
        ----------
        dialogues : list of str
            Raw dialogue texts.
        strategy : str
            One of 'greedy', 'beam4', 'beam8', 'nucleus'.
        batch_size : int
            Batch size for generation.

        Returns
        -------
        list of str
            Generated summaries.
        """
        prefix = self.config.get("prefix", "")
        device = self.model.device

        gen_kwargs = self._get_gen_kwargs(strategy)
        all_summaries = []

        for i in range(0, len(dialogues), batch_size):
            batch = dialogues[i:i + batch_size]
            inputs = self.tokenizer(
                [prefix + d for d in batch],
                max_length=self.config["max_input_len"],
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_length=self.config["generation_max_length"],
                    **gen_kwargs,
                )

            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            all_summaries.extend([s.strip() for s in decoded])

        return all_summaries

    @staticmethod
    def _get_gen_kwargs(strategy: str) -> dict:
        """Return generation kwargs for a given strategy name."""
        strategies = {
            "greedy": {},
            "beam4": {"num_beams": 4, "early_stopping": True},
            "beam8": {"num_beams": 8, "early_stopping": True},
            "nucleus": {"do_sample": True, "top_p": 0.92, "temperature": 0.7},
        }
        if strategy not in strategies:
            raise ValueError(f"Unknown strategy: {strategy}. Choose from {list(strategies)}")
        return strategies[strategy]

    # ------------------------------------------------------------------
    #  Save results
    # ------------------------------------------------------------------

    def save_results(self, output_path: str = None):
        """Save training history and evaluation results."""
        os.makedirs(str(METRICS_DIR), exist_ok=True)

        # Save training log
        model_short = self.model_name.split("/")[-1].replace("-", "_")
        if self._train_history:
            log_path = output_path or str(METRICS_DIR / f"{model_short}_training_log.csv")
            pd.DataFrame(self._train_history).to_csv(log_path, index=False)
            logger.info("Training log saved to %s", log_path)

    def get_training_history(self) -> list:
        """Return training history as list of dicts."""
        return self._train_history

    # ------------------------------------------------------------------
    #  Load saved model
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        model_name: str = None,
        config: dict = None,
    ) -> "TransformerTrainer":
        """
        Load a previously fine-tuned model from disk.

        Parameters
        ----------
        model_dir : str
            Directory containing the saved model and tokenizer.
        model_name : str, optional
            Original model name for config lookup.
        config : dict, optional
            Override config.

        Returns
        -------
        TransformerTrainer with loaded model and tokenizer.
        """
        obj = cls(model_name=model_name or "facebook/bart-base",
                  output_dir=model_dir, config=config)
        obj.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        obj.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir)
        logger.info("Loaded fine-tuned model from %s", model_dir)
        return obj
