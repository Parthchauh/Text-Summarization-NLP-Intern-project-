# Week 4 — Data Augmentation for Dialogue Summarization

**Week 4 of 6-week NLP Internship**  
**Task**: Project-Specific Enhancement — Data Augmentation  
**Dataset**: SAMSum (conversation summarization)  
**Model**: T5-small (fine-tuned)  
**Enhancement**: Back-Translation via Helsinki-NLP MarianMT

---

## Overview

Building on Week 3's T5-small fine-tuning (ROUGE-2: 15.70 on fast CPU run), Week 4 introduces **data augmentation via back-translation** to improve generalization. The SAMSum dataset (14,732 train samples) is augmented with paraphrased dialogues created by translating English → French → English.

A full ablation study compares:
- No augmentation (baseline)
- Back-translation at 10%, 30%, 50% augmentation ratios
- Synonym replacement at 30% (alternative method)

---

## Directory Structure

```
Week4_Submission/
├── README.md
├── requirements.txt
├── run_week4.py                    # Main ablation study runner
├── generate_notebooks.py           # Notebook generator
├── notebooks/
│   ├── 10_data_augmentation.ipynb  # Augmentation pipeline demo
│   └── 11_ablation_study.ipynb     # Full ablation study
├── src/
│   ├── __init__.py
│   ├── augmentation.py             # BackTranslator + SynonymReplacement
│   └── week4_visualization.py      # All Week 4 plots
├── models/                         # Saved model checkpoints (auto-created)
│   ├── t5_baseline_w4/
│   ├── t5_aug_bt10/
│   ├── t5_aug_bt30/
│   ├── t5_aug_bt50/
│   └── t5_aug_syn30/
└── results/                        # All outputs (auto-created)
    ├── metrics/
    │   ├── week4_ablation.csv      # Ablation table
    │   ├── week4_summary.json      # Full run summary
    │   └── predictions_*.csv       # Per-experiment predictions
    ├── plots/
    │   ├── week4_ablation_bar.png
    │   ├── week4_aug_ratio_vs_rouge.png
    │   ├── week4_method_comparison.png
    │   └── week4_cross_week_rouge.png
    └── experiment_logs/
        └── week4_run.log
```

---

## Experiments

### Experiment Configurations

| # | Name | Augmentation | Train Size |
|---|------|:------------:|:----------:|
| 1 | Baseline | None | 14,732 |
| 2 | BackTranslation 10% | EN→FR→EN (10%) | ~16,200 |
| 3 | **BackTranslation 30%** | **EN→FR→EN (30%)** | **~19,150** |
| 4 | BackTranslation 50% | EN→FR→EN (50%) | ~22,100 |
| 5 | Synonym Replacement 30% | WordNet synonyms (30%) | ~19,150 |

### Hyperparameters (all experiments identical)

| Config | Value |
|--------|-------|
| Model | `t5-small` (60M params) |
| Optimizer | AdamW |
| Learning rate | 3e-4 |
| Batch size | 4 |
| Epochs | 3 |
| Warmup steps | 200 |
| Max input length | 512 tokens |
| Max target length | 128 tokens |
| Eval strategy | beam search (k=4) |
| Seed | 42 |

---

## How to Run

### Full Run (GPU recommended — Google Colab T4)

```bash
# Install dependencies
pip install -r requirements.txt

# Run all 5 experiments (≈2-3 hours on T4 GPU)
python run_week4.py

# Run only specific experiments
python run_week4.py --experiments baseline aug30 synonym

# Skip back-translation (runs baseline + synonym only)
python run_week4.py --skip-aug
```

### Fast CPU Test (verify code works)

```bash
# 50 training steps per experiment, 500 training samples
python run_week4.py --fast
```

### Generate Notebooks

```bash
python generate_notebooks.py
```

---

## Augmentation Methods

### 1. Back-Translation (Primary)

```python
from src.augmentation import augment_dataset

# Augment 30% of training data via EN→FR→EN back-translation
aug_df = augment_dataset(train_df, method="back_translation", aug_ratio=0.30)
```

**Models used**:
- `Helsinki-NLP/opus-mt-en-fr` (EN→FR)  
- `Helsinki-NLP/opus-mt-fr-en` (FR→EN)

**How it works**: Dialogues are translated to French and back to English, producing natural paraphrases. Gold summaries are kept unchanged.

### 2. Synonym Replacement (Comparison)

```python
aug_df = augment_dataset(train_df, method="synonym_replacement", aug_ratio=0.30)
```

Replaces 15% of non-stopword words with random WordNet synonyms. Faster and offline, but less natural than back-translation.

---

## Requirements

See `requirements.txt`. Key dependencies:
- `transformers >= 4.40`
- `datasets >= 2.18`
- `evaluate >= 0.4`
- `torch >= 2.0`
- `sentencepiece` (required for MarianMT)
- `nltk` (for synonym replacement)
- `sacrebleu` (for ROUGE evaluation)

---

## Results

After running the experiments, results are saved to:
- `results/metrics/week4_ablation.csv` — Full ablation table
- `results/plots/` — All visualization plots

See [week4_report.md](report/week4_report.md) for full analysis.
