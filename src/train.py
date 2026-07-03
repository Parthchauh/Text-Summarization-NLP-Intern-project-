"""
src/train.py
============
Fine-tuning pipeline for training T5-small on the SAMSum dialogue summarization dataset.
"""

import os
import torch
import numpy as np
import evaluate
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer, 
    Seq2SeqTrainingArguments, 
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)

from src.config import (
    BASE_MODEL, MODEL_PREFIX, DATASET_NAME,
    MAX_INPUT_LENGTH, MAX_TARGET_LENGTH,
    LEARNING_RATE, BATCH_SIZE, GRADIENT_ACCUM, NUM_EPOCHS,
    WARMUP_RATIO, WEIGHT_DECAY, EVAL_STEPS, SAVE_STEPS,
    EARLY_STOPPING_PATIENCE, NUM_BEAMS, SEED,
    FINETUNED_DIR,
)
from src.utils import set_seed, get_logger

logger = get_logger(__name__)

# Load ROUGE evaluation metric once
rouge_metric = evaluate.load("rouge")


def tokenize_function(examples, tokenizer):
    """Preprocess and tokenize the dialogues and summaries."""
    # Prepend T5 prefix to inputs
    inputs = [MODEL_PREFIX + dialogue for dialogue in examples["dialogue"]]
    
    # Tokenize inputs
    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=False,
    )

    # Tokenize targets (summaries)
    labels = tokenizer(
        text_target=examples["summary"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding=False,
    )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def compute_metrics(eval_pred, tokenizer):
    """Compute ROUGE scores for model evaluation during training."""
    predictions, labels = eval_pred

    # Replace padding index (-100) with pad token ID so they can be decoded correctly
    predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    # Decode tokens back into strings
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # Clean whitespace
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]

    # Compute ROUGE
    results = rouge_metric.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=True,
    )

    return {
        "rouge1": round(results["rouge1"] * 100, 2),
        "rouge2": round(results["rouge2"] * 100, 2),
        "rougeL": round(results["rougeL"] * 100, 2),
    }


def train_model(model_name: str = BASE_MODEL, output_dir: str = None, use_fp16: bool = True):
    """Run the training pipeline to fine-tune T5-small."""
    set_seed(SEED)

    if output_dir is None:
        output_dir = str(FINETUNED_DIR)

    # 1. Load SAMSum Dataset
    logger.info("Loading SAMSum dataset...")
    dataset = load_dataset(DATASET_NAME)

    # 2. Load Model and Tokenizer
    logger.info(f"Loading pretrained model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # 3. Tokenize Dataset
    logger.info("Tokenizing dataset...")
    tokenized_datasets = dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing",
    )

    # 4. Define Training Arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUM,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        load_best_model_at_end=True,
        metric_for_best_model="rouge2",
        greater_is_better=True,
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        generation_num_beams=NUM_BEAMS,
        fp16=use_fp16,
        logging_steps=50,
        report_to="none",
        seed=SEED,
        save_total_limit=2,
    )

    # Data Collator handles dynamic padding of batches during training
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
    )

    # 5. Initialize Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=lambda x: compute_metrics(x, tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    # 6. Start Training
    logger.info("Starting model training...")
    trainer.train()

    # 7. Save Fine-Tuned Model and Tokenizer
    logger.info(f"Saving model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    logger.info("Training complete!")
    return trainer, tokenizer


if __name__ == "__main__":
    device_is_cuda = torch.cuda.is_available()
    print(f"Device detected: {'CUDA (GPU)' if device_is_cuda else 'CPU'}")
    train_model(use_fp16=device_is_cuda)
