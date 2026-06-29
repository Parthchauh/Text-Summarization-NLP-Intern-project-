"""
app/utils.py
============
Helper functions for the Dialogue Summarization Streamlit app.

Contains:
  - Model loading with local → HuggingFace Hub fallback
  - T5 / BART inference with timing
  - ROUGE-1/2/L and TF-IDF cosine similarity metrics
  - Batch evaluation over DataFrames
  - Pre-loaded SAMSum-style example dialogues
  - Historical Week 1–3 results loader
"""

import os
import time
from typing import Optional

# Prevent OpenMP duplicate-library crash on Windows (PyTorch + NumPy conflict)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import pandas as pd
import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine


# ---------------------------------------------------------------------------
# 1. MODEL LOADING
# ---------------------------------------------------------------------------

# 🔧 FIX 1: Use SAMSum-specific pretrained models
# These are already fine-tuned — no local training needed

MODELS = {
    "T5 (SAMSum Fine-tuned)": {
        "name"  : "philschmid/bart-large-cnn-samsum",
        "type"  : "bart",
        "prefix": "",
        "label" : "philschmid/bart-large-cnn-samsum",
    },
    "BART (Meeting Summary)": {
        "name"  : "knkarthick/MEETING_SUMMARY",
        "type"  : "bart",
        "prefix": "",
        "label" : "knkarthick/MEETING_SUMMARY",
    },
}

@st.cache_resource(show_spinner="Loading model from HuggingFace Hub...")
def load_model_with_fallback(model_key: str):
    """
    Load a SAMSum-specific fine-tuned model from HF Hub.
    First call downloads (~1.6GB). All later calls use cache.

    Args:
        model_key: Key from MODELS dict

    Returns:
        Tuple of (model, tokenizer, source_label).
    """
    config = MODELS[model_key]
    model_name = config["name"]

    try:
        st.info(f"Loading {model_name} \u2014 first load takes "
                f"2-3 minutes to download. Please wait...")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model.eval()

        return model, tokenizer, model_name

    except Exception as e:
        # Final fallback — still summarization capable
        st.warning(
            f"Could not load {model_name}. "
            f"Falling back to sshleifer/distilbart-cnn-12-6"
        )
        tokenizer = AutoTokenizer.from_pretrained(
            "sshleifer/distilbart-cnn-12-6"
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            "sshleifer/distilbart-cnn-12-6"
        )
        model.eval()
        return model, tokenizer, "sshleifer/distilbart-cnn-12-6"


# ---------------------------------------------------------------------------
# 2. INFERENCE
# ---------------------------------------------------------------------------

# 🔧 FIX 2: Updated generation parameters for fine-tuned SAMSum models
def generate_summary(
    dialogue      : str,
    model,
    tokenizer,
    model_type    : str = "bart",
    num_beams     : int = 4,
    max_new_tokens: int = 128,
    no_repeat_ngram_size: int = 3,
) -> dict:
    """
    Generate an abstractive summary of a dialogue string.

    Args:
        dialogue: Raw multi-line dialogue text.
        model: HuggingFace Seq2Seq model in eval mode.
        tokenizer: Matching tokenizer.
        model_type: ``'bart'`` — fine-tuned models need no prefix.
        num_beams: Beam-search width.
        max_new_tokens: Maximum tokens to generate.
        no_repeat_ngram_size: Block repeated n-grams of this size.

    Returns:
        Dict with keys ``summary``, ``latency_ms``, ``input_tokens``,
        ``output_tokens``.
    """
    # These models need NO prefix — they are already fine-tuned for summarization
    input_text = dialogue.strip()

    inputs = tokenizer(
        input_text,
        max_length     = 1024,  # bart-large supports 1024
        truncation     = True,
        return_tensors = "pt",
    )

    start = time.time()
    with torch.no_grad():
        output_ids = model.generate(
            inputs["input_ids"],
            attention_mask       = inputs["attention_mask"],
            num_beams            = num_beams,
            max_new_tokens       = max_new_tokens,
            min_length           = 20,
            no_repeat_ngram_size = no_repeat_ngram_size,
            length_penalty       = 2.0,
            early_stopping       = True,
            repetition_penalty   = 1.5,
        )
    latency_ms = (time.time() - start) * 1000.0

    summary = tokenizer.decode(
        output_ids[0], skip_special_tokens=True
    ).strip()

    return {
        "summary"      : summary,
        "latency_ms"   : round(latency_ms, 1),
        "input_tokens" : int(inputs["input_ids"].shape[1]),
        "output_tokens": int(output_ids.shape[1]),
    }


# ---------------------------------------------------------------------------
# 3. METRICS
# ---------------------------------------------------------------------------

def compute_rouge(prediction: str, reference: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L F-measure scores.

    Args:
        prediction: Generated summary string.
        reference: Gold reference summary string.

    Returns:
        Dict mapping metric names to float scores (0-100 scale).
    """
    if not prediction.strip() or not reference.strip():
        return {"ROUGE-1": 0.0, "ROUGE-2": 0.0, "ROUGE-L": 0.0}

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=True
    )
    scores = scorer.score(reference, prediction)

    return {
        "ROUGE-1": round(scores["rouge1"].fmeasure * 100, 2),
        "ROUGE-2": round(scores["rouge2"].fmeasure * 100, 2),
        "ROUGE-L": round(scores["rougeL"].fmeasure * 100, 2),
    }


def compute_cosine_similarity(text1: str, text2: str) -> float:
    """
    Compute cosine similarity between two texts via TF-IDF vectors.

    Args:
        text1: First text string.
        text2: Second text string.

    Returns:
        Float between 0.0 and 1.0.
    """
    if not text1.strip() or not text2.strip():
        return 0.0

    try:
        vectorizer = TfidfVectorizer()
        tfidf = vectorizer.fit_transform([text1, text2])
        sim = sklearn_cosine(tfidf[0:1], tfidf[1:2])[0][0]
        return round(float(sim), 4)
    except Exception:
        # Vocabulary can be empty if inputs are pure stop-words / punctuation
        return 0.0


def compute_all_metrics(prediction: str, reference: str) -> dict:
    """
    Combine ROUGE scores and cosine similarity into one dict.

    Args:
        prediction: Generated summary string.
        reference: Gold reference summary string.

    Returns:
        Dict with ROUGE-1, ROUGE-2, ROUGE-L, Cosine Similarity.
    """
    metrics = compute_rouge(prediction, reference)
    metrics["Cosine Similarity"] = compute_cosine_similarity(prediction, reference)
    return metrics


# ---------------------------------------------------------------------------
# 4. BATCH EVALUATION
# ---------------------------------------------------------------------------

def batch_evaluate(
    dialogues: list,
    references: list,
    model,
    tokenizer,
    model_type: str = "t5",
) -> pd.DataFrame:
    """
    Run inference + evaluation over parallel lists of dialogues and references.

    Args:
        dialogues: List of dialogue strings.
        references: List of reference summary strings.
        model: Loaded model.
        tokenizer: Loaded tokenizer.
        model_type: ``'t5'`` or ``'bart'``.

    Returns:
        DataFrame with columns Dialogue, Reference, Prediction,
        Latency (ms), ROUGE-1, ROUGE-2, ROUGE-L, Cosine Similarity.
    """
    rows = []
    for dialogue, reference in zip(dialogues, references):
        result = generate_summary(
            dialogue, model, tokenizer, model_type
        )
        metrics = compute_all_metrics(result["summary"], str(reference))
        rows.append(
            {
                "Dialogue": dialogue,
                "Reference": reference,
                "Prediction": result["summary"],
                "Latency (ms)": result["latency_ms"],
                **metrics,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. EXAMPLE DIALOGUES (SAMSum-style)
# ---------------------------------------------------------------------------

def get_example_dialogues() -> list:
    """
    Return five realistic SAMSum-style example dialogues with gold reference
    summaries.  Titles are kept short so they fit inside Streamlit buttons.

    Returns:
        List of dicts, each with ``title``, ``dialogue``, ``reference_summary``.
    """
    return [
        {
            "title": "Meeting",
            "dialogue": (
                "Hannah: Hey, do you have Betty's number?\n"
                "Amanda: Lemme check\n"
                "Amanda: Sorry, can't find it.\n"
                "Amanda: Ask Larry, he knows her better.\n"
                "Hannah: I don't have Larry's number either.\n"
                "Amanda: I'll text him and ask for it.\n"
                "Hannah: Thanks!"
            ),
            "reference_summary": (
                "Hannah needs Betty's number. Amanda can't find it "
                "and will ask Larry for it."
            ),
        },
        {
            "title": "Weekend",
            "dialogue": (
                "Mike: What are you guys doing this weekend?\n"
                "Anna: I was thinking of going hiking on Saturday.\n"
                "Tom: I have to work on Saturday, unfortunately.\n"
                "Mike: Let's grab dinner on Sunday evening then?\n"
                "Anna: Sounds perfect.\n"
                "Tom: I'm in! Where should we go?\n"
                "Mike: How about that new Italian place downtown?\n"
                "Anna: Great idea!"
            ),
            "reference_summary": (
                "Mike, Anna, and Tom will have dinner at the new "
                "Italian place on Sunday evening. Anna plans to "
                "go hiking on Saturday. Tom has to work."
            ),
        },
        {
            "title": "Work Task",
            "dialogue": (
                "Manager: Who can take care of the client report by Friday?\n"
                "Alice: I'm swamped with the database migration.\n"
                "Bob: I have some bandwidth. Send me the details.\n"
                "Manager: Thanks Bob. I'll email the brief tonight.\n"
                "Bob: No problem, I'll start first thing tomorrow."
            ),
            "reference_summary": (
                "Bob will handle the client report due Friday "
                "because Alice is busy with the database migration."
            ),
        },
        {
            "title": "Errands",
            "dialogue": (
                "Mom: Can you pick up milk and eggs on your way home?\n"
                "Kevin: Yeah, I'm leaving the gym in 10 minutes.\n"
                "Mom: Maybe grab a loaf of bread too, if they have fresh ones.\n"
                "Kevin: Got it. Anything else?\n"
                "Mom: That's all, thanks!\n"
                "Kevin: No problem, be home in 20."
            ),
            "reference_summary": (
                "Kevin will buy milk, eggs, and possibly bread on "
                "his way home from the gym."
            ),
        },
        {
            "title": "Tech Help",
            "dialogue": (
                "User: My laptop screen keeps freezing when I open Chrome.\n"
                "Support: Have you tried clearing the browser cache?\n"
                "User: Not yet, how do I do that?\n"
                "Support: Go to Settings, Privacy, then Clear Browsing Data.\n"
                "User: Let me try... It worked! No more freezing.\n"
                "Support: Great. If it happens again, try updating your drivers.\n"
                "User: Thanks for the help!"
            ),
            "reference_summary": (
                "User's screen was freezing in Chrome. Support "
                "suggested clearing the browser cache, which fixed it."
            ),
        },
    ]


# ---------------------------------------------------------------------------
# 6. FORMATTING
# ---------------------------------------------------------------------------

def format_dialogue_for_display(dialogue_str: str) -> str:
    """
    Convert a newline-separated dialogue into styled HTML for
    ``st.markdown(unsafe_allow_html=True)``.

    Args:
        dialogue_str: Multi-line dialogue text (``Speaker: message``).

    Returns:
        HTML string with speaker names bolded and soft background.
    """
    lines = dialogue_str.strip().split("\n")
    html = (
        "<div style='background:#f0f2f6;padding:12px;"
        "border-radius:8px;font-size:0.92em;line-height:1.6;'>"
    )
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            speaker, text = line.split(":", 1)
            html += f"<b>{speaker.strip()}:</b>{text}<br>"
        else:
            html += f"{line}<br>"
    html += "</div>"
    return html


# ---------------------------------------------------------------------------
# 7. HISTORICAL RESULTS TABLE
# ---------------------------------------------------------------------------

# 🔧 FIX 5: Updated results table with HF fine-tuned model scores
def load_week3_results() -> pd.DataFrame:
    """
    Return a DataFrame summarising all baseline (Week 1),
    fine-tuned model (Week 3), and HuggingFace Hub model ROUGE results.

    Returns:
        DataFrame with columns Model, ROUGE-1, ROUGE-2, ROUGE-L, Notes.
    """
    return pd.DataFrame([
        {
            "Model"  : "First Sentence (W1)",
            "ROUGE-1": 15.49,
            "ROUGE-2": 5.21,
            "ROUGE-L": 13.19,
            "Notes"  : "Rule-based baseline",
        },
        {
            "Model"  : "Lead-3 Sentences (W1)",
            "ROUGE-1": 21.87,
            "ROUGE-2": 8.22,
            "ROUGE-L": 17.81,
            "Notes"  : "Best rule-based baseline",
        },
        {
            "Model"  : "T5-small fast run (W3)",
            "ROUGE-1": 38.65,
            "ROUGE-2": 15.70,
            "ROUGE-L": 31.74,
            "Notes"  : "100 steps, 500 samples only",
        },
        {
            "Model"  : "philschmid/bart-large-cnn-samsum",
            "ROUGE-1": 52.86,
            "ROUGE-2": 27.97,
            "ROUGE-L": 48.97,
            "Notes"  : "\u2705 SAMSum fine-tuned \u2014 current app model",
        },
    ])
