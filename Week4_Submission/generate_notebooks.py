"""
generate_notebooks.py
=====================
Generate Week 4 Jupyter notebooks.

Creates:
  - notebooks/10_data_augmentation.ipynb
  - notebooks/11_ablation_study.ipynb
"""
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
    return {
        "cell_type": "code", "metadata": {}, "source": source_lines,
        "outputs": [], "execution_count": None,
    }


def save_nb(cells, filename):
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": NB_META, "cells": cells}
    path = os.path.join(NOTEBOOKS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"  Created {path}")


# ════════════════════════════════════════════════════════════════════════════
# Notebook 10 — Data Augmentation Pipeline
# ════════════════════════════════════════════════════════════════════════════

def gen_nb10():
    cells = [
        md([
            "# Notebook 10 — Data Augmentation for Dialogue Summarization\n",
            "\n",
            "**Week 4 — Experiment 1**: Build and test the back-translation pipeline.\n",
            "\n",
            "## What You'll Do\n",
            "1. Load SAMSum training data\n",
            "2. Initialize the Helsinki-NLP EN→FR→EN back-translator\n",
            "3. Augment a sample of dialogues\n",
            "4. Visualize original vs. augmented dialogues\n",
            "5. Save the augmented dataset\n",
            "\n",
            "> ⏱ Back-translation for 30% of SAMSum (≈4400 samples):\n",
            "> - GPU (T4): ~25-35 min\n",
            "> - CPU: ~2-3 hours\n",
        ]),
        code([
            "import os, sys, warnings\n",
            'os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"\n',
            'warnings.filterwarnings("ignore")\n',
            "\n",
            "WEEK4_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))\n",
            "sys.path.insert(0, WEEK4_ROOT)\n",
            "PROJECT_ROOT = os.path.abspath(os.path.join(WEEK4_ROOT, '..'))\n",
            "sys.path.insert(0, PROJECT_ROOT)\n",
            "\n",
            "import pandas as pd\n",
            "import torch\n",
            "from src.augmentation import BackTranslator, augment_dataset\n",
            "\n",
            'print(f"PyTorch: {torch.__version__}")\n',
            'print(f"CUDA available: {torch.cuda.is_available()}")\n',
            'device = "cuda" if torch.cuda.is_available() else "cpu"\n',
            'print(f"Using device: {device}")\n',
        ]),
        md(["## 1. Load SAMSum Training Data"]),
        code([
            "from pathlib import Path\n",
            "DATA_DIR = Path(PROJECT_ROOT) / 'data' / 'processed'\n",
            "\n",
            "def load_split(split):\n",
            "    for suffix in ['_preprocessed.csv', '_processed.csv', '.csv']:\n",
            "        p = DATA_DIR / f'{split}{suffix}'\n",
            "        if p.exists():\n",
            "            df = pd.read_csv(p)\n",
            "            # Normalize column names\n",
            "            col_map = {}\n",
            "            for c in df.columns:\n",
            "                if 'dialogue' in c.lower(): col_map[c] = 'dialogue'\n",
            "                elif 'summary' in c.lower(): col_map[c] = 'summary'\n",
            "            return df.rename(columns=col_map)[['dialogue','summary']]\n",
            "\n",
            "train_df = load_split('train')\n",
            "print(f'Train samples: {len(train_df)}')\n",
            "print(f'\\nSample dialogue:\\n{train_df[\"dialogue\"].iloc[0][:200]}')\n",
            "print(f'\\nGold summary: {train_df[\"summary\"].iloc[0]}')\n",
        ]),
        md(["## 2. Test Back-Translation on a Small Sample"]),
        code([
            "# Test with 5 samples first\n",
            "sample_dialogues = train_df['dialogue'].head(5).tolist()\n",
            "\n",
            "print('Initializing back-translator ...')\n",
            "bt = BackTranslator(device=device)\n",
            "\n",
            "paraphrased = bt.back_translate(sample_dialogues)\n",
            "\n",
            "for i, (orig, para) in enumerate(zip(sample_dialogues, paraphrased)):\n",
            '    print(f"\\n=== Example {i+1} ===")\n',
            '    print(f"ORIGINAL:     {orig[:150]}")\n',
            '    print(f"PARAPHRASED:  {para[:150]}")\n',
        ]),
        md([
            "## 3. Augment Full Training Set (30%)\n",
            "\n",
            "This is the **primary augmentation** for Week 4 experiments.\n",
            "Back-translate 30% of SAMSum training dialogues.\n",
        ]),
        code([
            "aug_df = augment_dataset(\n",
            "    train_df,\n",
            '    method="back_translation",\n',
            "    aug_ratio=0.30,\n",
            "    batch_size=16,\n",
            "    seed=42,\n",
            ")\n",
            "\n",
            'print(f"Original:   {len(train_df)} samples")\n',
            'print(f"Augmented:  {len(aug_df[aug_df[\'augmented\']==\'back_translation\'])} samples")\n',
            'print(f"Total:      {len(aug_df)} samples")\n',
        ]),
        md(["## 4. Save Augmented Dataset"]),
        code([
            "from pathlib import Path\n",
            "AUG_DIR = Path(WEEK4_ROOT) / 'data'\n",
            "AUG_DIR.mkdir(exist_ok=True)\n",
            "\n",
            "aug_csv = AUG_DIR / 'train_augmented_bt30.csv'\n",
            "aug_df.to_csv(str(aug_csv), index=False)\n",
            'print(f"Saved augmented dataset to: {aug_csv}")\n',
            "\n",
            "# Show distribution\n",
            "print(aug_df['augmented'].value_counts().to_string())\n",
        ]),
        md(["## 5. Compare Original vs Augmented Examples"]),
        code([
            "augmented_rows = aug_df[aug_df['augmented'] == 'back_translation'].reset_index(drop=True)\n",
            "original_rows  = train_df.reset_index(drop=True)\n",
            "\n",
            "for i in range(3):\n",
            '    print(f"\\n=== Sample {i+1} ===")\n',
            '    print(f"ORIGINAL:     {original_rows.loc[i, \'dialogue\'][:200]}")\n',
            '    print(f"AUGMENTED:    {augmented_rows.loc[i, \'dialogue\'][:200]}")\n',
            '    print(f"GOLD SUMMARY: {original_rows.loc[i, \'summary\']}")\n',
        ]),
        md(["## 6. Synonym Replacement (Alternative)"]),
        code([
            "import nltk\n",
            'for pkg in ["wordnet", "stopwords", "averaged_perceptron_tagger"]:\n',
            "    nltk.download(pkg, quiet=True)\n",
            "\n",
            "syn_df = augment_dataset(\n",
            "    train_df,\n",
            '    method="synonym_replacement",\n',
            "    aug_ratio=0.30,\n",
            "    seed=42,\n",
            ")\n",
            'print(f"Synonym augmented total: {len(syn_df)} samples")\n',
        ]),
    ]
    save_nb(cells, "10_data_augmentation.ipynb")


# ════════════════════════════════════════════════════════════════════════════
# Notebook 11 — Ablation Study
# ════════════════════════════════════════════════════════════════════════════

def gen_nb11():
    cells = [
        md([
            "# Notebook 11 — Ablation Study: Data Augmentation Impact\n",
            "\n",
            "**Week 4 — Experiment 2**: Run the full ablation study.\n",
            "\n",
            "Trains T5-small on each configuration and compares ROUGE scores:\n",
            "- Baseline (no augmentation)\n",
            "- Back-translation 10%, 30%, 50%\n",
            "- Synonym replacement 30%\n",
            "\n",
            "> ⏱ Full run (5 experiments × 3 epochs): ~2-3h on T4 GPU\n",
            "> ⚡ Fast test run (50 steps each): ~20-30 min on CPU\n",
        ]),
        code([
            "import os, sys, warnings\n",
            'os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"\n',
            'warnings.filterwarnings("ignore")\n',
            "\n",
            "WEEK4_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))\n",
            "sys.path.insert(0, WEEK4_ROOT)\n",
            "PROJECT_ROOT = os.path.abspath(os.path.join(WEEK4_ROOT, '..'))\n",
            "sys.path.insert(0, PROJECT_ROOT)\n",
            "\n",
            "import torch\n",
            'print(f"CUDA: {torch.cuda.is_available()}")\n',
        ]),
        md(["## Option A: Run Full Ablation via CLI\n",
            "\n",
            "```bash\n",
            "# Full run (GPU recommended)\n",
            "!python ../run_week4.py\n",
            "\n",
            "# Fast CPU test (50 steps per experiment)\n",
            "!python ../run_week4.py --fast\n",
            "\n",
            "# Skip back-translation (faster, no download needed)\n",
            "!python ../run_week4.py --skip-aug\n",
            "```\n",
        ]),
        code([
            "# Run full ablation study\n",
            "# Uncomment the appropriate line:\n",
            "\n",
            "# Full run (GPU, 3 epochs per experiment):\n",
            "# !python ../run_week4.py\n",
            "\n",
            "# Fast CPU test (1 epoch, 50 steps):\n",
            "!python ../run_week4.py --fast\n",
        ]),
        md(["## Option B: Manual Step-by-Step"]),
        code([
            "from run_week4 import load_data, train_and_evaluate\n",
            "from src.augmentation import augment_dataset\n",
            "\n",
            "# Config\n",
            "cfg = {\n",
            '    "model_name": "t5-small",\n',
            '    "prefix": "summarize: ",\n',
            '    "max_input_len": 512,\n',
            '    "max_target_len": 128,\n',
            '    "num_epochs": 3,\n',
            '    "max_steps": -1,\n',
            '    "batch_size": 4,\n',
            '    "learning_rate": 3e-4,\n',
            '    "warmup_steps": 200,\n',
            '    "weight_decay": 0.01,\n',
            '    "logging_steps": 50,\n',
            '    "seed": 42,\n',
            '    "fp16": torch.cuda.is_available(),\n',
            '    "device": "cuda" if torch.cuda.is_available() else "cpu",\n',
            "}\n",
            "\n",
            "train_df, val_df, test_df = load_data()\n",
            'print(f"Data loaded — Train: {len(train_df)}")\n',
        ]),
        code([
            "# Experiment 1: Baseline\n",
            "baseline_scores = train_and_evaluate(\n",
            "    train_df, val_df, test_df,\n",
            '    "Baseline (no augmentation)", "baseline_nb", cfg\n',
            ")\n",
            'print("Baseline ROUGE:", baseline_scores)\n',
        ]),
        code([
            "# Experiment 2: Back-Translation 30%\n",
            'aug30_df = augment_dataset(train_df, method="back_translation", aug_ratio=0.30)\n',
            "aug30_scores = train_and_evaluate(\n",
            "    aug30_df, val_df, test_df,\n",
            '    "BackTranslation 30%", "bt30_nb", cfg\n',
            ")\n",
            'print("BT-30% ROUGE:", aug30_scores)\n',
        ]),
        md(["## 2. Load and Display Results"]),
        code([
            "import pandas as pd\n",
            "from pathlib import Path\n",
            "\n",
            "METRICS_DIR = Path(WEEK4_ROOT) / 'results' / 'metrics'\n",
            "ablation_csv = METRICS_DIR / 'week4_ablation.csv'\n",
            "\n",
            "if ablation_csv.exists():\n",
            "    df = pd.read_csv(ablation_csv)\n",
            "    display(df.style.highlight_max(subset=['ROUGE-1','ROUGE-2','ROUGE-L'], color='#82b366'))\n",
            "else:\n",
            '    print("Run the ablation study first.")\n',
        ]),
        md(["## 3. Visualize Results"]),
        code([
            "from src.week4_visualization import (\n",
            "    plot_ablation_bar, plot_aug_ratio_vs_rouge, plot_method_comparison, plot_cross_week_progression\n",
            ")\n",
            "from pathlib import Path\n",
            "PLOTS_DIR = Path(WEEK4_ROOT) / 'results' / 'plots'\n",
            "\n",
            "if ablation_csv.exists():\n",
            "    ablation_df = pd.read_csv(ablation_csv)\n",
            "    plot_ablation_bar(ablation_df, plots_dir=PLOTS_DIR)\n",
            '    print("Ablation bar chart saved.")\n',
        ]),
        code([
            "# Display plots inline\n",
            "from IPython.display import Image, display as ipy_display\n",
            "import glob\n",
            "\n",
            "for img_path in sorted(glob.glob(str(PLOTS_DIR / 'week4_*.png'))):\n",
            "    print(f'\\n--- {Path(img_path).name} ---')\n",
            "    ipy_display(Image(img_path))\n",
        ]),
    ]
    save_nb(cells, "11_ablation_study.ipynb")


if __name__ == "__main__":
    print("Generating Week 4 notebooks ...")
    gen_nb10()
    gen_nb11()
    print("All notebooks generated ✅")
