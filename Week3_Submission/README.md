# Week 3 — Transformer Fine-tuning for Abstractive Dialogue Summarization

**Dialogue Summarization on SAMSum Dataset**  
*Internship Project — Week 3 of 6*

---

## Objective

Fine-tune pretrained **encoder-decoder transformers** for **abstractive dialogue summarization** on SAMSum:

- **Primary model**: `facebook/bart-base` — BART encoder-decoder (140M params)
- **Secondary model**: `t5-small` — Text-to-Text Transfer Transformer (60M params)
- **Task**: Read a full dialogue → generate a concise free-text summary
- **Evaluation**: ROUGE-1, ROUGE-2, ROUGE-L on generated summaries vs gold summaries

This is a **seq2seq generation** task — unlike Week 2's extractive classification approach.

---

## Quick Start

### 1. Install Requirements

```bash
cd Week3_Submission
pip install -r requirements.txt
```

### 2. Run All Experiments

```bash
python run_week3.py --full
```

### 3. Run Individual Models

```bash
python run_week3.py --model t5        # Train T5-small first (faster)
python run_week3.py --model bart      # Train BART-base
python run_week3.py --model all       # Train both sequentially
python run_week3.py --compare         # Decoding strategy comparison (needs saved BART)
```

### 4. Notebooks

```bash
cd notebooks
jupyter notebook
```

- `07_bart_finetuning.ipynb` — BART training + evaluation
- `08_t5_finetuning.ipynb` — T5 training + evaluation
- `09_transformer_comparison.ipynb` — Cross-model and cross-week analysis

---

## Hardware Notes

| Hardware | T5-small | BART-base |
|----------|----------|-----------|
| **CPU only** | ~25-40 min | ~45-90 min |
| **GPU (T4/V100)** | ~3-5 min | ~8-12 min |

- On CPU: batch size is set to 4 (reduce to 2 if OOM)
- FP16 is automatically enabled only when CUDA is available

---

## Experiments

### Experiment 1 — BART Fine-tuning

| Config | Value |
|--------|-------|
| Model | `facebook/bart-base` (140M params) |
| Epochs | 4 |
| Learning rate | 5e-5 |
| Batch size | 4 |
| Max input tokens | 512 |
| Max target tokens | 128 |
| Beam search | k=4 |
| Optimizer | AdamW (weight_decay=0.01) |
| Warmup | 200 steps |

### Experiment 2 — T5-small Fine-tuning

| Config | Value |
|--------|-------|
| Model | `t5-small` (60M params) |
| Epochs | 5 |
| Learning rate | 3e-4 |
| Input prefix | `"summarize: "` |
| Batch size | 4 |
| Other | Same as BART |

### Experiment 3 — Decoding Strategy Comparison

Compare 4 strategies on 100 test samples (using fine-tuned BART):

| Strategy | Parameters |
|----------|------------|
| Greedy | default |
| Beam Search (k=4) | `num_beams=4, early_stopping=True` |
| Beam Search (k=8) | `num_beams=8, early_stopping=True` |
| Nucleus Sampling | `do_sample=True, top_p=0.92, temperature=0.7` |

---

## Results Summary

*(Populated after running experiments)*

### Model Comparison

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|-------|:-------:|:-------:|:-------:|
| BART-base (beam=4) | — | — | — |
| T5-small (beam=4) | — | — | — |

### Cross-Week Progression

| Week | Best Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|------|-----------|:-------:|:-------:|:-------:|
| W1 | Lead-3 baseline | — | — | — |
| W2 | TF-IDF Extractive | — | — | — |
| W3 | BART fine-tuned | — | — | — |

### Decoding Strategies (BART)

| Strategy | ROUGE-1 | ROUGE-2 | ROUGE-L | Latency (ms/sample) |
|----------|:-------:|:-------:|:-------:|:-------------------:|
| Greedy | — | — | — | — |
| Beam (k=4) | — | — | — | — |
| Beam (k=8) | — | — | — | — |
| Nucleus (p=0.92) | — | — | — | — |

---

## File Structure

```
Week3_Submission/
├── README.md
├── requirements.txt
├── run_week3.py                        # CLI entry point
├── generate_notebooks.py               # Notebook generator
├── notebooks/
│   ├── 07_bart_finetuning.ipynb        # Experiment 1
│   ├── 08_t5_finetuning.ipynb          # Experiment 2
│   └── 09_transformer_comparison.ipynb # Experiment 3
├── src/
│   ├── __init__.py
│   ├── transformer_trainer.py          # TransformerTrainer class
│   ├── data_pipeline.py                # Data loading & tokenization
│   ├── generation_utils.py             # Decoding strategy comparison
│   ├── week3_metrics.py                # ROUGE metrics
│   └── week3_visualization.py          # 6 plot functions
├── models/
│   ├── bart_base_finetuned/            # Saved BART model
│   └── t5_small_finetuned/             # Saved T5 model
├── results/
│   ├── metrics/
│   │   ├── week3_results.csv
│   │   ├── full_comparison_w1_w2_w3.csv
│   │   ├── bart_base_training_log.csv
│   │   ├── t5_small_training_log.csv
│   │   └── generation_strategy_comparison.csv
│   ├── plots/
│   │   ├── bart_base_training_curve.png
│   │   ├── t5_small_training_curve.png
│   │   ├── rouge_progression_w1_w2_w3.png
│   │   ├── beam_vs_sampling_comparison.png
│   │   ├── length_vs_rouge_scatter.png
│   │   └── qualitative_examples.png
│   └── experiment_logs/
│       └── week3_run.log
└── report/
    └── week3_report.md
```

---

## Key Design Decisions

1. **BART over BERT**: BART is an encoder-decoder model designed for generation; BERT/DistilBERT are encoder-only and cannot generate text.
2. **T5 as secondary**: Smaller (60M vs 140M params), uses text-to-text format with "summarize:" prefix — good ablation target.
3. **DataCollatorForSeq2Seq**: Dynamic padding instead of max_length padding for memory efficiency.
4. **predict_with_generate**: Required for Seq2SeqTrainer to run generation during evaluation (not just compute loss).
5. **CPU-friendly defaults**: Batch size 4, fp16 conditional on CUDA, reasonable epoch counts.

---

## Limitations

1. **CPU training time**: Without a GPU, full training takes 1-2 hours per model
2. **No DistilBART**: Would reduce inference time but requires separate setup
3. **Fixed beam width**: No adaptive beam search or length penalty tuning
4. **English only**: SAMSum is English; no multilingual experiments

---

## Week 4 Goals

- Implement LoRA / QLoRA parameter-efficient fine-tuning
- Experiment with PEGASUS and LED (Longformer Encoder-Decoder) for longer dialogues
- Add BERTScore and human evaluation metrics
- Deploy best model with a simple Gradio/Streamlit demo
