"""
src/inference.py
================
Load the fine-tuned T5 model (or fallback to Hugging Face model) and generate summaries.
"""

import time
import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.config import (
    FINETUNED_DIR, HF_FALLBACK_MODEL, BASE_MODEL,
    MAX_INPUT_LENGTH, NUM_BEAMS, NO_REPEAT_NGRAM_SIZE,
    LENGTH_PENALTY, REPETITION_PENALTY, MIN_SUMMARY_LENGTH,
    MAX_NEW_TOKENS,
)
from src.dialogue_formatter import format_for_t5, format_for_bart
from src.utils import get_logger, get_device

logger = get_logger(__name__)


def load_model(model_path: str = None):
    """
    Load the model from a local directory, or download from HuggingFace if not found.
    
    Returns:
        tuple: (model, tokenizer, source_label, model_type)
    """
    if model_path is None:
        model_path = str(FINETUNED_DIR)

    device = get_device()

    # 1. Try to load local fine-tuned model
    if os.path.isdir(model_path) and os.path.isfile(os.path.join(model_path, "config.json")):
        logger.info(f"Loading local fine-tuned model from {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        model.to(device)
        model.eval()
        return model, tokenizer, f"Local: {model_path}", "t5"

    # 2. Fallback to pre-trained HuggingFace model
    logger.info(f"Local model not found. Downloading fallback model {HF_FALLBACK_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(HF_FALLBACK_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(HF_FALLBACK_MODEL)
    model.to(device)
    model.eval()
    return model, tokenizer, HF_FALLBACK_MODEL, "bart"


def summarize(
    dialogue: str,
    model,
    tokenizer,
    model_type: str = "t5",
    num_beams: int = NUM_BEAMS,
    max_new_tokens: int = MAX_NEW_TOKENS,
    no_repeat_ngram_size: int = NO_REPEAT_NGRAM_SIZE,
    length_penalty: float = LENGTH_PENALTY,
    repetition_penalty: float = REPETITION_PENALTY,
) -> dict:
    """
    Generate a summary for a given dialogue using the loaded model.
    """
    device = next(model.parameters()).device

    # Format the input dialogue according to model requirements
    if model_type == "t5":
        input_text = format_for_t5(dialogue)
        max_input_len = MAX_INPUT_LENGTH
    else:
        input_text = format_for_bart(dialogue)
        max_input_len = 1024

    # Convert text to input tensors
    inputs = tokenizer(
        input_text,
        max_length=max_input_len,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    # Generate summary tokens using beam search
    start_time = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            min_length=MIN_SUMMARY_LENGTH,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            early_stopping=True,
            do_sample=False,  # Use deterministic search for factual summary
        )
    latency_ms = (time.perf_counter() - start_time) * 1000

    # Convert output tokens back to text
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

    return {
        "summary": summary,
        "latency_ms": round(latency_ms, 1),
        "input_tokens": int(inputs["input_ids"].shape[1]),
        "output_tokens": int(output_ids.shape[1]),
    }


def batch_summarize(
    dialogues: list,
    model,
    tokenizer,
    model_type: str = "t5",
    **gen_kwargs,
) -> list:
    """Generate summaries for a list of dialogues sequentially."""
    results = []
    for dialogue in dialogues:
        result = summarize(dialogue, model, tokenizer, model_type, **gen_kwargs)
        results.append(result)
    return results


if __name__ == "__main__":
    # Test execution
    model, tokenizer, source, mtype = load_model()
    print(f"Model loaded successfully from: {source}")

    sample_dialogue = (
        "Hannah: Hey, do you have Betty's number?\n"
        "Amanda: Lemme check\n"
        "Amanda: Sorry, can't find it.\n"
        "Hannah: No problem, thanks."
    )
    result = summarize(sample_dialogue, model, tokenizer, mtype)
    print(f"\nSummary:\n{result['summary']}")
    print(f"Latency: {result['latency_ms']} ms")
