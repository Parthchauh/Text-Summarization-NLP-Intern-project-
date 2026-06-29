# Week 5 — Evaluation & Comparison for Dialogue Summarization

**Week 5 of 6-week NLP Internship**  
**Task**: Comprehensive Evaluation & Cross-Week Comparison  
**Dataset**: SAMSum (conversation summarization)  
**Models Evaluated**: Lead-3 (W1), T5-small (W3), T5 + Augmentation (W4)

---

## Overview

Week 5 performs a rigorous evaluation of all models built in Weeks 1–4. Instead of training a new model, this week focuses on **understanding model behavior** through:

- Multi-metric evaluation (ROUGE-1/2/L + BERTScore)
- Per-sample error analysis (hallucination, truncation, repetition)
- Length and compression ratio analysis
- Bootstrap significance testing
- Qualitative example selection (best / worst / median)
- 7 publication-quality dark-themed visualizations

---

## Directory Structure

```
Week5_Submission/
├── README.md
├── requirements.txt
├── run_week5.py                    # Main evaluation runner
├── generate_notebooks.py           # Notebook generator
├── notebooks/
│   ├── 12_evaluation.ipynb        # Full evaluation walkthrough
│   └── 13_comparison.ipynb        # Cross-week comparison analysis
├── src/
│   ├── __init__.py
│   ├── evaluation.py              # Evaluation functions (ROUGE, BERTScore, errors)
│   └── week5_visualization.py     # All Week 5 plots (7 types)
├── models/                        # Auto-created if re-training needed
├── report/
│   └── week5_report.md           # Full report (fill after running)
└── results/                       # All outputs (auto-created)
    ├── metrics/
    │   ├── cross_week_comparison.csv
    │   ├── per_sample_rouge.csv
    │   ├── error_analysis.csv
    │   ├── qualitative_best.csv
    │   ├── qualitative_worst.csv
    │   ├── qualitative_median.csv
    │   └── week5_summary.json
    ├── plots/
    │   ├── week5_cross_week_comparison.png
    │   ├── week5_rouge_distribution.png
    │   ├── week5_error_breakdown.png
    │   ├── week5_length_analysis.png
    │   ├── week5_radar_chart.png
    │   ├── week5_bootstrap_ci.png
    │   └── week5_summary_dashboard.png
    └── experiment_logs/
        └── week5_run.log
```

---

## Evaluation Components

### 1. Cross-Week ROUGE Comparison
Re-evaluates Lead-3 (W1), T5-small (W3), and T5+Augmentation (W4) on the **same** test set for fair comparison.

### 2. BERTScore
Uses `microsoft/deberta-xlarge-mnli` for semantic similarity scoring. Falls back to `distilbert-base-uncased` if the larger model is unavailable.

### 3. Error Analysis
Categorizes each prediction:
- **Hallucination**: Mentions entities not in the dialogue
- **Truncation**: Summary < 50% of reference length
- **Repetition**: Contains repeated 3-gram phrases
- **Good**: No errors detected

### 4. Bootstrap Significance Testing
1000-iteration bootstrap resampling to compute 95% CI for ROUGE-2 differences:
- W4 Augmented vs W3 Baseline
- W3 T5 vs W1 Lead-3

### 5. Qualitative Examples
Selects top-5 best, worst, and median predictions by ROUGE-2 for human review.

---

## How to Run

### Full Run (GPU recommended — Google Colab T4)

```bash
# Install dependencies
pip install -r requirements.txt

# Full evaluation (~1-2 hours on T4 GPU)
python run_week5.py

# Skip BERTScore (faster)
python run_week5.py --skip-bertscore
```

### Fast CPU Test (verify code works)

```bash
# 200 test samples, skip BERTScore (~10-15 min CPU)
python run_week5.py --fast
```

### Generate Notebooks

```bash
python generate_notebooks.py
```

---

## Requirements

See `requirements.txt`. Key additions over Week 4:
- `bert-score >= 0.3.13` (for BERTScore evaluation)
- All other dependencies carried forward from Week 4

---

## Results

After running, results are saved to:
- `results/metrics/week5_summary.json` — Full evaluation summary
- `results/metrics/cross_week_comparison.csv` — ROUGE table
- `results/plots/` — All 7 visualization plots

See [week5_report.md](report/week5_report.md) for full analysis.
