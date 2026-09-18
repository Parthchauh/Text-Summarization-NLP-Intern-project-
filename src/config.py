"""
src/config.py
=============
Central configuration for paths, model hyperparameters, and constants.
All paths are resolved dynamically — no hardcoded absolute paths.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# PATHS (dynamic, works on any machine)
# ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR        = PROJECT_ROOT / "data"
RAW_DIR         = DATA_DIR / "raw"
PROCESSED_DIR   = DATA_DIR / "processed"

RESULTS_DIR     = PROJECT_ROOT / "results"
PLOTS_DIR       = RESULTS_DIR / "plots"
METRICS_DIR     = RESULTS_DIR / "metrics"
EXAMPLES_DIR    = RESULTS_DIR / "examples"

MODELS_DIR      = PROJECT_ROOT / "models"
FINETUNED_DIR   = MODELS_DIR / "t5-small-samsum"

REPORT_DIR      = PROJECT_ROOT / "report"

# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
DATASET_NAME    = "samsum"          # HuggingFace datasets ID
DIALOGUE_COL    = "dialogue"
SUMMARY_COL     = "summary"

# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
BASE_MODEL      = "t5-small"        # 60M params — fast training, good quality
MODEL_PREFIX    = "summarize: "     # Required prefix for T5 summarization

# HuggingFace Hub fallback (pre-trained on SAMSum, no local training needed)
HF_FALLBACK_MODEL = "philschmid/bart-large-cnn-samsum"

# ─────────────────────────────────────────────
# TRAINING HYPERPARAMETERS
# ─────────────────────────────────────────────
MAX_INPUT_LENGTH    = 512           # T5-small max input tokens
MAX_TARGET_LENGTH   = 128           # Max summary tokens
LEARNING_RATE       = 3e-4          # Standard for T5 fine-tuning
BATCH_SIZE          = 8             # Per-device (Colab T4: 16GB VRAM)
GRADIENT_ACCUM      = 2             # Effective batch size = 16
NUM_EPOCHS          = 3             # 3 epochs over SAMSum (14K samples)
WARMUP_RATIO        = 0.1           # 10% warmup steps
WEIGHT_DECAY        = 0.01          # L2 regularization
EVAL_STEPS          = 250           # Evaluate every 250 steps
SAVE_STEPS          = 250           # Save checkpoint every 250 steps
EARLY_STOPPING_PATIENCE = 2        # Stop if val ROUGE-2 doesn't improve for 2 evals

# ─────────────────────────────────────────────
# GENERATION / DECODING (anti-hallucination)
# ─────────────────────────────────────────────
NUM_BEAMS               = 4        # Beam search width
NO_REPEAT_NGRAM_SIZE    = 3        # Block repeated 3-grams
LENGTH_PENALTY          = 1.0      # Neutral — >1.5 forces longer text → hallucination risk
REPETITION_PENALTY      = 1.2      # Mild token repetition penalty
MIN_SUMMARY_LENGTH      = 10       # Minimum output tokens
MAX_NEW_TOKENS          = 128      # Maximum output tokens

# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
ROUGE_KEYS = ["rouge1", "rouge2", "rougeL"]
SEED       = 42

# ─────────────────────────────────────────────
# DIRECTORY SETUP
# ─────────────────────────────────────────────
def setup_directories():
    """Create all project directories."""
    for d in [RAW_DIR, PROCESSED_DIR, PLOTS_DIR, METRICS_DIR,
              EXAMPLES_DIR, FINETUNED_DIR, REPORT_DIR]:
        os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
    setup_directories()
    print(f"✅ Project root: {PROJECT_ROOT}")
    print(f"✅ All directories created.")
