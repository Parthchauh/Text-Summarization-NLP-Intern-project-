#!/usr/bin/env python
"""
run_week2.py
============
CLI entry point for all Week 2 experiments.

Usage
-----
    python run_week2.py --experiment all
    python run_week2.py --experiment tfidf
    python run_week2.py --experiment embeddings
    python run_week2.py --experiment comparison
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Ensure Week2 src is importable (must come FIRST so local src/ beats project src/)
WEEK2_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = WEEK2_ROOT.parent

# WEEK2_ROOT at position 0 so `from src.*` resolves to Week2's src/
sys.path.insert(0, str(WEEK2_ROOT))
# PROJECT_ROOT after, so Week1 utilities (metrics, config) are still reachable
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(1, str(PROJECT_ROOT))

from src.classical_ml import ClassicalMLExperiment, RESULTS_DIR, METRICS_DIR, PLOTS_DIR, LOGS_DIR


def setup_logging():
    """Configure logging to file + console."""
    os.makedirs(str(LOGS_DIR), exist_ok=True)
    log_file = LOGS_DIR / "week2_run.log"

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(log_file), mode="w", encoding="utf-8"),
    ]
    logging.basicConfig(level=logging.INFO, format=fmt, handlers=handlers)
    return logging.getLogger("week2")


def ensure_dirs():
    """Create all output directories."""
    for d in [RESULTS_DIR, METRICS_DIR, PLOTS_DIR, LOGS_DIR]:
        os.makedirs(str(d), exist_ok=True)


def run_tfidf(exp: ClassicalMLExperiment, logger):
    logger.info("=" * 60)
    logger.info("EXPERIMENT 1: TF-IDF + Classical ML")
    logger.info("=" * 60)
    exp.run_tfidf_experiments()
    exp._build_error_analysis()
    exp.save_results()


def run_embeddings(exp: ClassicalMLExperiment, logger):
    logger.info("=" * 60)
    logger.info("EXPERIMENT 2: Embedding-Based Models")
    logger.info("=" * 60)
    exp.run_embedding_experiments()
    exp.save_results()


def run_comparison(exp: ClassicalMLExperiment, logger):
    logger.info("=" * 60)
    logger.info("EXPERIMENT 3: Model Comparison")
    logger.info("=" * 60)
    exp._generate_comparison_plots()
    exp.save_results()


def main():
    parser = argparse.ArgumentParser(
        description="Week 2 — Classical NLP & Embedding-Based Models",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        default="all",
        choices=["all", "tfidf", "embeddings", "comparison"],
        help="Which experiment to run (default: all)",
    )
    args = parser.parse_args()

    ensure_dirs()
    logger = setup_logging()
    logger.info("Week 2 experiment runner started.")
    logger.info("Experiment: %s", args.experiment)

    exp = ClassicalMLExperiment()
    exp.load_data()

    if args.experiment in ("all", "tfidf"):
        run_tfidf(exp, logger)
    if args.experiment in ("all", "embeddings"):
        run_embeddings(exp, logger)
    if args.experiment in ("all", "comparison"):
        run_comparison(exp, logger)

    exp.save_results()
    logger.info("All experiments complete. Results in %s", RESULTS_DIR)
    logger.info("✅ run_week2.py finished successfully")


if __name__ == "__main__":
    main()
