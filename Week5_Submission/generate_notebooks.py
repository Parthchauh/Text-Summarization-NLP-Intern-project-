"""
generate_notebooks.py
=====================
Generate Week 5 Jupyter notebooks.

Creates:
  - notebooks/12_evaluation.ipynb
  - notebooks/13_comparison.ipynb
"""
import json
import os

NOTEBOOKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "notebooks")
os.makedirs(NOTEBOOKS_DIR, exist_ok=True)


def make_cell(cell_type, source, metadata=None):
    """Create a notebook cell."""
    cell = {
        "cell_type": cell_type,
        "source": source if isinstance(source, list) else source.split("\n"),
        "metadata": metadata or {},
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def make_notebook(cells, title="Notebook"):
    """Create a notebook dict."""
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "cells": cells,
    }


def create_evaluation_notebook():
    """Create notebook 12: Full Evaluation Walkthrough."""
    cells = [
        make_cell("markdown", [
            "# 📊 Notebook 12 — Comprehensive Evaluation\n",
            "\n",
            "**Week 5 of 6-week NLP Internship**\n",
            "\n",
            "This notebook walks through the full evaluation pipeline:\n",
            "1. Load test data and generate predictions from all models\n",
            "2. Compute ROUGE and BERTScore metrics\n",
            "3. Run per-sample error analysis\n",
            "4. Perform bootstrap significance testing\n",
            "5. Generate visualizations\n",
        ]),
        make_cell("code", [
            "# Install dependencies (Colab)\n",
            "# !pip install transformers datasets evaluate rouge-score bert-score torch pandas matplotlib seaborn tqdm\n",
        ]),
        make_cell("code", [
            "import os, sys\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import warnings\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "# Add project root to path\n",
            "WEEK5_ROOT = os.path.dirname(os.path.abspath('.'))\n",
            "sys.path.insert(0, WEEK5_ROOT)\n",
            "\n",
            "from src.evaluation import (\n",
            "    compute_rouge_scores,\n",
            "    compute_rouge_per_sample,\n",
            "    compute_bertscore,\n",
            "    compute_length_stats,\n",
            "    categorize_errors,\n",
            "    summarize_errors,\n",
            "    select_qualitative_examples,\n",
            "    bootstrap_significance,\n",
            ")\n",
            "\n",
            "print('✅ Imports successful')\n",
        ]),
        make_cell("markdown", [
            "## 1. Load Test Data\n",
        ]),
        make_cell("code", [
            "# Load test data\n",
            "DATA_DIR = os.path.join(WEEK5_ROOT, '..', 'data', 'processed')\n",
            "\n",
            "test_df = None\n",
            "for suffix in ['_preprocessed.csv', '_processed.csv', '.csv']:\n",
            "    p = os.path.join(DATA_DIR, f'test{suffix}')\n",
            "    if os.path.exists(p):\n",
            "        test_df = pd.read_csv(p)\n",
            "        break\n",
            "\n",
            "if test_df is not None:\n",
            "    # Normalize columns\n",
            "    col_map = {}\n",
            "    for c in test_df.columns:\n",
            "        if 'dialogue' in c.lower(): col_map[c] = 'dialogue'\n",
            "        elif 'summary' in c.lower(): col_map[c] = 'summary'\n",
            "    test_df = test_df.rename(columns=col_map)\n",
            "    print(f'Test set: {len(test_df)} samples')\n",
            "    print(test_df.head(2))\n",
            "else:\n",
            "    print('❌ Test data not found. Upload to data/processed/')\n",
        ]),
        make_cell("markdown", [
            "## 2. Generate Predictions\n",
            "\n",
            "### 2.1 Lead-3 Baseline (W1)\n",
        ]),
        make_cell("code", [
            "def generate_lead3(dialogues):\n",
            "    preds = []\n",
            "    for d in dialogues:\n",
            "        sentences = [s.strip() for s in d.replace('\\r\\n', '\\n').split('\\n') if s.strip()]\n",
            "        preds.append(' '.join(sentences[:3]))\n",
            "    return preds\n",
            "\n",
            "lead3_preds = generate_lead3(test_df['dialogue'].tolist())\n",
            "print(f'Generated {len(lead3_preds)} Lead-3 predictions')\n",
            "print('Example:', lead3_preds[0][:200])\n",
        ]),
        make_cell("markdown", [
            "### 2.2 T5-small Predictions\n",
            "\n",
            "Load the best model from Week 3 or Week 4, or train a fresh one.\n",
        ]),
        make_cell("code", [
            "import torch\n",
            "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM\n",
            "\n",
            "# Try loading saved model, otherwise use t5-small pretrained\n",
            "model_name = 't5-small'  # Change to path of fine-tuned model if available\n",
            "tokenizer = AutoTokenizer.from_pretrained(model_name)\n",
            "model = AutoModelForSeq2SeqLM.from_pretrained(model_name)\n",
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n",
            "model = model.to(device)\n",
            "model.eval()\n",
            "\n",
            "print(f'Model loaded on {device}')\n",
        ]),
        make_cell("code", [
            "# Generate T5 predictions\n",
            "def generate_t5_preds(dialogues, batch_size=8):\n",
            "    preds = []\n",
            "    for i in range(0, len(dialogues), batch_size):\n",
            "        batch = ['summarize: ' + d for d in dialogues[i:i+batch_size]]\n",
            "        inputs = tokenizer(batch, max_length=512, truncation=True, padding=True, return_tensors='pt').to(device)\n",
            "        with torch.no_grad():\n",
            "            outputs = model.generate(**inputs, max_length=128, num_beams=4)\n",
            "        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)\n",
            "        preds.extend([p.strip() for p in decoded])\n",
            "        if (i // batch_size) % 10 == 0:\n",
            "            print(f'  Batch {i//batch_size + 1}/{(len(dialogues)-1)//batch_size + 1}')\n",
            "    return preds\n",
            "\n",
            "t5_preds = generate_t5_preds(test_df['dialogue'].tolist())\n",
            "print(f'Generated {len(t5_preds)} T5 predictions')\n",
        ]),
        make_cell("markdown", [
            "## 3. Compute Metrics\n",
        ]),
        make_cell("code", [
            "references = test_df['summary'].tolist()\n",
            "\n",
            "# ROUGE scores\n",
            "lead3_rouge = compute_rouge_scores(lead3_preds, references)\n",
            "t5_rouge = compute_rouge_scores(t5_preds, references)\n",
            "\n",
            "print('Lead-3 ROUGE:', lead3_rouge)\n",
            "print('T5     ROUGE:', t5_rouge)\n",
        ]),
        make_cell("code", [
            "# Per-sample ROUGE for T5 (best model)\n",
            "per_sample = compute_rouge_per_sample(t5_preds, references)\n",
            "print(per_sample.describe())\n",
        ]),
        make_cell("markdown", [
            "## 4. Error Analysis\n",
        ]),
        make_cell("code", [
            "dialogues = test_df['dialogue'].tolist()\n",
            "error_df = categorize_errors(t5_preds, references, dialogues)\n",
            "error_counts = summarize_errors(error_df)\n",
            "print('Error counts:', error_counts)\n",
        ]),
        make_cell("markdown", [
            "## 5. Bootstrap Significance Test\n",
        ]),
        make_cell("code", [
            "lead3_per_sample = compute_rouge_per_sample(lead3_preds, references)\n",
            "\n",
            "result = bootstrap_significance(\n",
            "    lead3_per_sample['ROUGE-2'].tolist(),\n",
            "    per_sample['ROUGE-2'].tolist(),\n",
            "    n_bootstrap=1000,\n",
            ")\n",
            "print('T5 vs Lead-3 (ROUGE-2):')\n",
            "print(f'  Mean diff: {result[\"mean_diff\"]:.4f}')\n",
            "print(f'  95% CI: [{result[\"ci_lower\"]:.4f}, {result[\"ci_upper\"]:.4f}]')\n",
            "print(f'  p-value: {result[\"p_value\"]:.4f}')\n",
            "print(f'  Significant at 0.05: {result[\"significant_at_005\"]}')\n",
        ]),
        make_cell("markdown", [
            "## 6. Qualitative Examples\n",
        ]),
        make_cell("code", [
            "qual = select_qualitative_examples(t5_preds, references, dialogues, per_sample, n=3)\n",
            "\n",
            "print('\\n=== BEST PREDICTIONS ===')\n",
            "for _, row in qual['best'].iterrows():\n",
            "    print(f'\\nROUGE-2: {row[\"ROUGE-2\"]:.1f}')\n",
            "    print(f'Ref: {row[\"reference\"][:150]}')\n",
            "    print(f'Pred: {row[\"prediction\"][:150]}')\n",
            "\n",
            "print('\\n\\n=== WORST PREDICTIONS ===')\n",
            "for _, row in qual['worst'].iterrows():\n",
            "    print(f'\\nROUGE-2: {row[\"ROUGE-2\"]:.1f}')\n",
            "    print(f'Ref: {row[\"reference\"][:150]}')\n",
            "    print(f'Pred: {row[\"prediction\"][:150]}')\n",
        ]),
        make_cell("markdown", [
            "## 7. Summary\n",
            "\n",
            "Week 5 evaluation complete! Key outputs:\n",
            "- Cross-week ROUGE comparison\n",
            "- Per-sample error analysis\n",
            "- Bootstrap significance testing\n",
            "- Qualitative example review\n",
        ]),
    ]
    return make_notebook(cells)


def create_comparison_notebook():
    """Create notebook 13: Cross-Week Comparison Analysis."""
    cells = [
        make_cell("markdown", [
            "# 📈 Notebook 13 — Cross-Week Comparison\n",
            "\n",
            "**Week 5 of 6-week NLP Internship**\n",
            "\n",
            "Visualize and compare results across all 5 weeks.\n",
        ]),
        make_cell("code", [
            "import os, sys, json\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "import matplotlib\n",
            "matplotlib.use('Agg')\n",
            "import matplotlib.pyplot as plt\n",
            "\n",
            "WEEK5_ROOT = os.path.dirname(os.path.abspath('.'))\n",
            "sys.path.insert(0, WEEK5_ROOT)\n",
            "\n",
            "from src.week5_visualization import (\n",
            "    plot_cross_week_comparison,\n",
            "    plot_rouge_distribution,\n",
            "    plot_error_breakdown,\n",
            "    plot_length_analysis,\n",
            "    plot_radar_chart,\n",
            "    plot_summary_dashboard,\n",
            ")\n",
            "from pathlib import Path\n",
            "\n",
            "METRICS_DIR = Path(WEEK5_ROOT) / 'results' / 'metrics'\n",
            "PLOTS_DIR = Path(WEEK5_ROOT) / 'results' / 'plots'\n",
            "\n",
            "print('✅ Imports successful')\n",
        ]),
        make_cell("markdown", [
            "## 1. Load Results\n",
        ]),
        make_cell("code", [
            "# Try loading saved results\n",
            "summary_path = METRICS_DIR / 'week5_summary.json'\n",
            "if summary_path.exists():\n",
            "    with open(summary_path) as f:\n",
            "        summary = json.load(f)\n",
            "    print('Loaded saved results:')\n",
            "    print(json.dumps(summary['results'], indent=2))\n",
            "else:\n",
            "    print('No saved results found. Run run_week5.py first.')\n",
            "    # Use placeholder data for demo\n",
            "    summary = {\n",
            "        'results': {\n",
            "            'Lead-3 (W1)': {'ROUGE-1': 21.87, 'ROUGE-2': 8.22, 'ROUGE-L': 17.81},\n",
            "            'T5-small (W3)': {'ROUGE-1': 38.65, 'ROUGE-2': 15.70, 'ROUGE-L': 31.74},\n",
            "            'T5 + Aug (W4)': {'ROUGE-1': 40.50, 'ROUGE-2': 17.20, 'ROUGE-L': 33.90},\n",
            "        }\n",
            "    }\n",
        ]),
        make_cell("markdown", [
            "## 2. Cross-Week Bar Chart\n",
        ]),
        make_cell("code", [
            "from src.evaluation import build_cross_week_table\n",
            "\n",
            "cross_df = build_cross_week_table(summary['results'])\n",
            "print(cross_df.to_string(index=False))\n",
            "\n",
            "plot_cross_week_comparison(cross_df, PLOTS_DIR)\n",
            "print('\\n✅ Plot saved to', PLOTS_DIR / 'week5_cross_week_comparison.png')\n",
        ]),
        make_cell("markdown", [
            "## 3. ROUGE Distribution\n",
        ]),
        make_cell("code", [
            "# Load per-sample ROUGE if available\n",
            "per_sample_path = METRICS_DIR / 'per_sample_rouge.csv'\n",
            "if per_sample_path.exists():\n",
            "    per_sample = pd.read_csv(per_sample_path)\n",
            "    plot_rouge_distribution(per_sample, PLOTS_DIR)\n",
            "    print('✅ Distribution plot saved')\n",
            "else:\n",
            "    print('No per-sample data. Run run_week5.py first.')\n",
        ]),
        make_cell("markdown", [
            "## 4. Error Analysis Visualization\n",
        ]),
        make_cell("code", [
            "error_path = METRICS_DIR / 'error_analysis.csv'\n",
            "if error_path.exists():\n",
            "    error_df = pd.read_csv(error_path)\n",
            "    from src.evaluation import summarize_errors\n",
            "    error_counts = summarize_errors(error_df)\n",
            "    plot_error_breakdown(error_counts, PLOTS_DIR)\n",
            "    print('Error counts:', error_counts)\n",
            "    print('✅ Error breakdown plot saved')\n",
            "else:\n",
            "    print('No error analysis data. Run run_week5.py first.')\n",
        ]),
        make_cell("markdown", [
            "## 5. Radar Chart\n",
        ]),
        make_cell("code", [
            "plot_radar_chart(summary['results'], PLOTS_DIR)\n",
            "print('✅ Radar chart saved')\n",
        ]),
        make_cell("markdown", [
            "## 6. Summary\n",
            "\n",
            "All comparison plots generated! Check the `results/plots/` directory.\n",
        ]),
    ]
    return make_notebook(cells)


def main():
    print("Generating Week 5 notebooks ...")

    nb12 = create_evaluation_notebook()
    path12 = os.path.join(NOTEBOOKS_DIR, "12_evaluation.ipynb")
    with open(path12, "w", encoding="utf-8") as f:
        json.dump(nb12, f, indent=1, ensure_ascii=False)
    print(f"  ✅ {path12}")

    nb13 = create_comparison_notebook()
    path13 = os.path.join(NOTEBOOKS_DIR, "13_comparison.ipynb")
    with open(path13, "w", encoding="utf-8") as f:
        json.dump(nb13, f, indent=1, ensure_ascii=False)
    print(f"  ✅ {path13}")

    print("\nDone! Generated 2 notebooks.")


if __name__ == "__main__":
    main()
