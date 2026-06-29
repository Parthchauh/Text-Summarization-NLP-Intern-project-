import os
from pathlib import Path

# Project paths using pathlib
PROJECT_ROOT = Path(r"D:\Dialogue Summarization internshipd w1")
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INTERIM_DIR = DATA_DIR / "interim"

RESULTS_DIR = PROJECT_ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
METRICS_DIR = RESULTS_DIR / "metrics"
LOGS_DIR = RESULTS_DIR / "experiment_logs"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_MODEL_DIR = MODELS_DIR / "baseline"
TRANSFORMER_MODEL_DIR = MODELS_DIR / "transformers"

REPORT_DIR = PROJECT_ROOT / "report"

# Week1 Submission folder layout
SUBMISSION_ROOT = PROJECT_ROOT / "Week1_Submission"
SUBMISSION_NOTEBOOKS = SUBMISSION_ROOT / "notebooks"
SUBMISSION_RESULTS = SUBMISSION_ROOT / "results"
SUBMISSION_SRC = SUBMISSION_ROOT / "src"

# Constants
DATASET_ID = "nileshmalode1/samsum-dataset-text-summarization"
TOKENIZER_NAME = "t5-small"
MAX_TOKEN_LENGTH = 512
RANDOM_SEED = 42
PLOT_DPI = 300
ROUGE_KEYS = ["rouge1", "rouge2", "rougeL"]
N_EVAL_SAMPLES = 100

def setup_directories():
    """Create all required project directories in a structured manner."""
    directories = [
        RAW_DIR,
        PROCESSED_DIR,
        INTERIM_DIR,
        PLOTS_DIR,
        METRICS_DIR,
        LOGS_DIR,
        PREDICTIONS_DIR,
        BASELINE_MODEL_DIR,
        TRANSFORMER_MODEL_DIR,
        REPORT_DIR,
        SUBMISSION_ROOT,
        SUBMISSION_NOTEBOOKS,
        SUBMISSION_RESULTS,
        SUBMISSION_SRC
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

if __name__ == "__main__":
    setup_directories()
    print("✅ src/config.py completed successfully")
