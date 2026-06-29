"""Generate Week 3 Jupyter notebooks."""
import json
import os

NOTEBOOKS_DIR = os.path.join(os.path.dirname(__file__), "notebooks")
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

NB_META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.0"},
}


def md(source_lines):
    return {"cell_type": "markdown", "metadata": {}, "source": source_lines}


def code(source_lines):
    return {"cell_type": "code", "metadata": {}, "source": source_lines, "outputs": [], "execution_count": None}


def save_nb(cells, filename):
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": NB_META, "cells": cells}
    path = os.path.join(NOTEBOOKS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"  Created {path}")


# ======================================================================
#  Notebook 07 — BART Fine-tuning
# ======================================================================

def gen_nb07():
    cells = [
        md([
            "# Notebook 07 — BART Fine-tuning for Dialogue Summarization\n",
            "\n",
            "**Week 3 Experiment 1**: Fine-tune `facebook/bart-base` on SAMSum.\n",
            "\n",
            "## Approach\n",
            "- Seq2seq generation: dialogue → summary\n",
            "- Tokenize with BartTokenizer (max_input=512, max_target=128)\n",
            "- Train with Seq2SeqTrainer for 4 epochs\n",
            "- Evaluate with ROUGE-1/2/L\n",
        ]),
        code([
            "import os, sys, warnings\n",
            'os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"\n',
            'warnings.filterwarnings("ignore")\n',
            "\n",
            "WEEK3_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))\n",
            "sys.path.insert(0, WEEK3_ROOT)\n",
            "PROJECT_ROOT = os.path.abspath(os.path.join(WEEK3_ROOT, '..'))\n",
            "sys.path.insert(0, PROJECT_ROOT)\n",
            "\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import torch\n",
            "\n",
            "from src.transformer_trainer import TransformerTrainer\n",
            "from src.data_pipeline import load_samsum_splits\n",
            "from src.week3_metrics import compute_rouge\n",
            "from src.week3_visualization import plot_training_curve\n",
            "\n",
            'print(f"PyTorch: {torch.__version__}")\n',
            'print(f"CUDA: {torch.cuda.is_available()}")\n',
            'print("Imports OK ✅")\n',
        ]),
        md(["## 1. Load Data"]),
        code([
            "train_df, val_df, test_df = load_samsum_splits()\n",
            'print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")\n',
            'print(f"\\nSample dialogue:\\n{train_df.iloc[0][\'dialogue\'][:200]}")\n',
            'print(f"\\nGold summary: {train_df.iloc[0][\'summary\']}")\n',
        ]),
        md(["## 2. Initialize BART Trainer"]),
        code([
            "bart_config = {\n",
            '    "num_train_epochs": 4,\n',
            '    "learning_rate": 5e-5,\n',
            '    "per_device_train_batch_size": 4,  # Reduce to 2 if OOM\n',
            '    "per_device_eval_batch_size": 4,\n',
            '    "warmup_steps": 200,\n',
            '    "weight_decay": 0.01,\n',
            '    "generation_max_length": 128,\n',
            '    "generation_num_beams": 4,\n',
            '    "logging_steps": 50,\n',
            '    "max_input_len": 512,\n',
            '    "max_target_len": 128,\n',
            '    "prefix": "",\n',
            "}\n",
            "\n",
            "trainer = TransformerTrainer(\n",
            '    model_name="facebook/bart-base",\n',
            '    output_dir="../models/bart_finetuned",\n',
            "    config=bart_config,\n",
            ")\n",
            'print("Trainer initialized ✅")\n',
        ]),
        md(["## 3. Load Data and Tokenize"]),
        code([
            "trainer.load_data()\n",
            "trainer.tokenize_dataset()\n",
            'print(f"Tokenized — Train: {len(trainer.train_dataset)} | Val: {len(trainer.val_dataset)} | Test: {len(trainer.test_dataset)}")\n',
        ]),
        md(["## 4. Fine-tune BART\n", "\n", "⏱ ~45 min on CPU, ~8 min on GPU"]),
        code([
            "trainer.train()\n",
            "trainer.save_results()\n",
            'print("Training complete ✅")\n',
        ]),
        md(["## 5. Evaluate on Test Set"]),
        code([
            'test_scores = trainer.evaluate(split="test")\n',
            'print(f"\\nTest Results:")\n',
            'print(f"  ROUGE-1: {test_scores[\'rouge1\']:.2f}")\n',
            'print(f"  ROUGE-2: {test_scores[\'rouge2\']:.2f}")\n',
            'print(f"  ROUGE-L: {test_scores[\'rougeL\']:.2f}")\n',
        ]),
        md(["## 6. Training Curve"]),
        code([
            "history = trainer.get_training_history()\n",
            "if history:\n",
            "    display(pd.DataFrame(history))\n",
            '    plot_training_curve(history, model_label="BART Base")\n',
            '    print("Training curve saved ✅")\n',
        ]),
        md(["## 7. Sample Predictions"]),
        code([
            'sample_dialogues = test_df["dialogue"].tolist()[:5]\n',
            'sample_refs = test_df["summary"].tolist()[:5]\n',
            'sample_preds = trainer.generate_summaries(sample_dialogues, strategy="beam4")\n',
            "\n",
            "for i, (d, r, p) in enumerate(zip(sample_dialogues, sample_refs, sample_preds)):\n",
            '    print(f"\\n--- Example {i+1} ---")\n',
            '    print(f"Dialogue: {d[:150]}...")\n',
            '    print(f"Gold:     {r}")\n',
            '    print(f"BART:     {p}")\n',
        ]),
    ]
    save_nb(cells, "07_bart_finetuning.ipynb")


# ======================================================================
#  Notebook 08 — T5-small Fine-tuning
# ======================================================================

def gen_nb08():
    cells = [
        md([
            "# Notebook 08 — T5-small Fine-tuning for Dialogue Summarization\n",
            "\n",
            "**Week 3 Experiment 2**: Fine-tune `t5-small` on SAMSum.\n",
            "\n",
            "## Key Differences from BART\n",
            '- Input prefix: `"summarize: "` prepended to every dialogue\n',
            "- Higher learning rate: 3e-4 (vs 5e-5 for BART)\n",
            "- 5 epochs (T5-small converges slower)\n",
            "- Smaller model: 60M params\n",
        ]),
        code([
            "import os, sys, warnings\n",
            'os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"\n',
            'warnings.filterwarnings("ignore")\n',
            "\n",
            "WEEK3_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))\n",
            "sys.path.insert(0, WEEK3_ROOT)\n",
            "PROJECT_ROOT = os.path.abspath(os.path.join(WEEK3_ROOT, '..'))\n",
            "sys.path.insert(0, PROJECT_ROOT)\n",
            "\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import torch\n",
            "\n",
            "from src.transformer_trainer import TransformerTrainer\n",
            "from src.data_pipeline import load_samsum_splits\n",
            "from src.week3_metrics import compute_rouge\n",
            "from src.week3_visualization import plot_training_curve\n",
            "\n",
            'print(f"PyTorch: {torch.__version__}")\n',
            'print(f"CUDA: {torch.cuda.is_available()}")\n',
            'print("Imports OK ✅")\n',
        ]),
        md(["## 1. Load Data"]),
        code([
            "train_df, val_df, test_df = load_samsum_splits()\n",
            'print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")\n',
        ]),
        md(["## 2. Initialize T5 Trainer"]),
        code([
            "t5_config = {\n",
            '    "num_train_epochs": 5,\n',
            '    "learning_rate": 3e-4,\n',
            '    "per_device_train_batch_size": 4,\n',
            '    "per_device_eval_batch_size": 4,\n',
            '    "warmup_steps": 200,\n',
            '    "weight_decay": 0.01,\n',
            '    "generation_max_length": 128,\n',
            '    "generation_num_beams": 4,\n',
            '    "logging_steps": 50,\n',
            '    "max_input_len": 512,\n',
            '    "max_target_len": 128,\n',
            '    "prefix": "summarize: ",  # T5 requires task prefix\n',
            "}\n",
            "\n",
            "trainer = TransformerTrainer(\n",
            '    model_name="t5-small",\n',
            '    output_dir="../models/t5_finetuned",\n',
            "    config=t5_config,\n",
            ")\n",
            'print("T5 Trainer initialized ✅")\n',
        ]),
        md(["## 3. Tokenize"]),
        code([
            "trainer.load_data()\n",
            "trainer.tokenize_dataset()\n",
            'print(f"Tokenized — Train: {len(trainer.train_dataset)} | Val: {len(trainer.val_dataset)} | Test: {len(trainer.test_dataset)}")\n',
        ]),
        md(["## 4. Fine-tune T5\n", "\n", "⏱ ~25 min on CPU, ~5 min on GPU"]),
        code([
            "trainer.train()\n",
            "trainer.save_results()\n",
            'print("T5 training complete ✅")\n',
        ]),
        md(["## 5. Evaluate on Test Set"]),
        code([
            'test_scores = trainer.evaluate(split="test")\n',
            'print(f"\\nT5 Test Results:")\n',
            'print(f"  ROUGE-1: {test_scores[\'rouge1\']:.2f}")\n',
            'print(f"  ROUGE-2: {test_scores[\'rouge2\']:.2f}")\n',
            'print(f"  ROUGE-L: {test_scores[\'rougeL\']:.2f}")\n',
        ]),
        md(["## 6. Training Curve"]),
        code([
            "history = trainer.get_training_history()\n",
            "if history:\n",
            "    display(pd.DataFrame(history))\n",
            '    plot_training_curve(history, model_label="T5 Small")\n',
            '    print("T5 training curve saved ✅")\n',
        ]),
        md(["## 7. Sample Predictions"]),
        code([
            'sample_dialogues = test_df["dialogue"].tolist()[:5]\n',
            'sample_refs = test_df["summary"].tolist()[:5]\n',
            'sample_preds = trainer.generate_summaries(sample_dialogues, strategy="beam4")\n',
            "\n",
            "for i, (d, r, p) in enumerate(zip(sample_dialogues, sample_refs, sample_preds)):\n",
            '    print(f"\\n--- Example {i+1} ---")\n',
            '    print(f"Dialogue: {d[:150]}...")\n',
            '    print(f"Gold:     {r}")\n',
            '    print(f"T5:       {p}")\n',
        ]),
    ]
    save_nb(cells, "08_t5_finetuning.ipynb")


# ======================================================================
#  Notebook 09 — Transformer Comparison
# ======================================================================

def gen_nb09():
    cells = [
        md([
            "# Notebook 09 — Transformer Comparison & Cross-Week Analysis\n",
            "\n",
            "**Week 3 Experiment 3**: Compare BART vs T5, decoding strategies,\n",
            "and compile a master ROUGE table across all 3 weeks.\n",
        ]),
        code([
            "import os, sys, warnings\n",
            'os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"\n',
            'warnings.filterwarnings("ignore")\n',
            "\n",
            "WEEK3_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))\n",
            "sys.path.insert(0, WEEK3_ROOT)\n",
            "PROJECT_ROOT = os.path.abspath(os.path.join(WEEK3_ROOT, '..'))\n",
            "sys.path.insert(0, PROJECT_ROOT)\n",
            "\n",
            "import pandas as pd\n",
            "import torch\n",
            "\n",
            "from src.transformer_trainer import TransformerTrainer, METRICS_DIR, MODELS_DIR\n",
            "from src.data_pipeline import load_samsum_splits\n",
            "from src.generation_utils import compare_decoding_strategies\n",
            "from src.week3_metrics import compute_rouge\n",
            "from src.week3_visualization import (\n",
            "    plot_rouge_progression, plot_beam_vs_sampling,\n",
            "    plot_length_vs_rouge, plot_qualitative_examples,\n",
            ")\n",
            "\n",
            'print("Imports OK ✅")\n',
        ]),
        md(["## 1. Load Test Data"]),
        code([
            "_, _, test_df = load_samsum_splits()\n",
            'test_dialogues = test_df["dialogue"].tolist()\n',
            'test_references = test_df["summary"].tolist()\n',
            'print(f"Test set: {len(test_df)} samples")\n',
        ]),
        md(["## 2. Load Fine-tuned Models"]),
        code([
            "# Load BART\n",
            'bart_dir = str(MODELS_DIR / "bart_base_finetuned")\n',
            "bart_trainer = TransformerTrainer.from_pretrained(\n",
            '    bart_dir, model_name="facebook/bart-base"\n',
            ")\n",
            "\n",
            "# Load T5\n",
            't5_dir = str(MODELS_DIR / "t5_small_finetuned")\n',
            "t5_trainer = TransformerTrainer.from_pretrained(\n",
            '    t5_dir, model_name="t5-small",\n',
            '    config={"prefix": "summarize: "},\n',
            ")\n",
            "\n",
            'print("Models loaded ✅")\n',
        ]),
        md(["## 3. BART vs T5 — Test Set ROUGE"]),
        code([
            '# BART predictions\n',
            'bart_preds = bart_trainer.generate_summaries(test_dialogues, strategy="beam4")\n',
            "bart_scores = compute_rouge(bart_preds, test_references)\n",
            "\n",
            "# T5 predictions\n",
            't5_preds = t5_trainer.generate_summaries(test_dialogues, strategy="beam4")\n',
            "t5_scores = compute_rouge(t5_preds, test_references)\n",
            "\n",
            'print("BART:", bart_scores)\n',
            'print("T5:  ", t5_scores)\n',
        ]),
        md(["## 4. Decoding Strategy Comparison (BART)"]),
        code([
            "strategy_df = compare_decoding_strategies(\n",
            "    model=bart_trainer.model,\n",
            "    tokenizer=bart_trainer.tokenizer,\n",
            "    test_dialogues=test_dialogues,\n",
            "    test_references=test_references,\n",
            "    n_samples=100,\n",
            ")\n",
            "display(strategy_df)\n",
        ]),
        code([
            "plot_beam_vs_sampling(strategy_df)\n",
            'print("Beam vs sampling plot saved ✅")\n',
        ]),
        md(["## 5. Cross-Week ROUGE Comparison"]),
        code([
            "# Week 1 baselines\n",
            "def first_sentence(d):\n",
            "    lines = [l.strip() for l in str(d).split('\\\\n') if l.strip()]\n",
            "    if lines:\n",
            "        parts = lines[0].split(':', 1)\n",
            "        return parts[1].strip() if len(parts) == 2 else lines[0]\n",
            "    return ''\n",
            "\n",
            "def lead3(d):\n",
            "    lines = [l.strip() for l in str(d).split('\\\\n') if l.strip()]\n",
            "    sents = []\n",
            "    for l in lines[:3]:\n",
            "        parts = l.split(':', 1)\n",
            "        sents.append(parts[1].strip() if len(parts) == 2 else l)\n",
            "    return ' '.join(sents)\n",
            "\n",
            "# Compute W1 baselines\n",
            "w1_first = [first_sentence(d) for d in test_dialogues]\n",
            "w1_lead3 = [lead3(d) for d in test_dialogues]\n",
            "\n",
            "w1_first_scores = compute_rouge(w1_first, test_references)\n",
            "w1_lead3_scores = compute_rouge(w1_lead3, test_references)\n",
            "\n",
            'print("W1 First Sentence:", w1_first_scores)\n',
            'print("W1 Lead-3:", w1_lead3_scores)\n',
        ]),
        code([
            "# Master comparison table\n",
            "comparison = pd.DataFrame([\n",
            '    {"Week": "W1", "Model": "W1: First Sentence", **w1_first_scores},\n',
            '    {"Week": "W1", "Model": "W1: Lead-3", **w1_lead3_scores},\n',
            '    {"Week": "W3", "Model": "W3: BART (beam=4)", **bart_scores},\n',
            '    {"Week": "W3", "Model": "W3: T5 (beam=4)", **t5_scores},\n',
            "])\n",
            'comparison.rename(columns={"rouge1": "ROUGE-1", "rouge2": "ROUGE-2", "rougeL": "ROUGE-L"}, inplace=True)\n',
            "display(comparison)\n",
            'comparison.to_csv(str(METRICS_DIR / "full_comparison_w1_w2_w3.csv"), index=False)\n',
            'print("Master table saved ✅")\n',
        ]),
        code([
            "plot_rouge_progression(comparison)\n",
            'print("ROUGE progression plot saved ✅")\n',
        ]),
        md(["## 6. Length vs ROUGE Scatter"]),
        code([
            "plot_length_vs_rouge(\n",
            "    test_dialogues, bart_preds, test_references,\n",
            "    tokenizer=bart_trainer.tokenizer,\n",
            ")\n",
            'print("Length scatter saved ✅")\n',
        ]),
        md(["## 7. Qualitative Examples"]),
        code([
            "plot_qualitative_examples(\n",
            "    test_dialogues, test_references, bart_preds, t5_preds,\n",
            ")\n",
            'print("Qualitative examples saved ✅")\n',
        ]),
    ]
    save_nb(cells, "09_transformer_comparison.ipynb")


if __name__ == "__main__":
    print("Generating Week 3 notebooks ...")
    gen_nb07()
    gen_nb08()
    gen_nb09()
    print("All notebooks generated ✅")
