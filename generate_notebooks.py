import os
import json
from pathlib import Path

N_EVAL_SAMPLES = 100
notebooks_dir = Path(r"D:\Dialogue Summarization internshipd w1\notebooks")
os.makedirs(notebooks_dir, exist_ok=True)

def create_cell(cell_type, source):
    return {
        "cell_type": cell_type,
        "metadata": {},
        "source": [line + "\n" for line in source] if isinstance(source, list) else [source + "\n"]
    }

# ----------------------------------------------------
# 1. 01_data_analysis.ipynb
# ----------------------------------------------------
cells_01 = [
    create_cell("markdown", [
        "# Dialogue Summarization Internship - Week 1",
        "## Notebook 01: Exploratory Data Analysis (EDA)",
        "This notebook loads the SAMSum dataset from Kaggle, generates key structural statistics, analyzes dialogue length and speaker distributions, and saves raw caching files."
    ]),
    create_cell("code", [
        "import os",
        "import sys",
        "from pathlib import Path",
        "import pandas as pd",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "",
        "# Add src to python path if needed",
        "sys.path.append(str(Path(os.getcwd()).parent))",
        "from src.config import setup_directories, RAW_DIR",
        "from src.dataset_loader import load_samsum_dataset, get_dataset_statistics, save_dataset_to_csv, extract_speakers",
        "from src.visualization import plot_length_distribution, plot_speaker_distribution, plot_cumulative_length",
        "",
        "setup_directories()",
        "print('Directories initialized successfully.')"
    ]),
    create_cell("markdown", [
        "### Load Dataset from Kaggle",
        "We download the SAMSum dataset directly using `kagglehub` dynamically."
    ]),
    create_cell("code", [
        "print('Downloading dataset via kagglehub...')"
        "dataset = load_samsum_dataset()",
        "print('Dataset splits:', dataset.keys())",
        "for split in dataset:",
        "    print(f'{split} split size: {len(dataset[split])}')"
    ]),
    create_cell("markdown", [
        "### Save Raw Dataset splits to Disk"
    ]),
    create_cell("code", [
        "save_dataset_to_csv(dataset)",
        "print('Saved raw files in:', RAW_DIR)"
    ]),
    create_cell("markdown", [
        "### Extract Dataset structural statistics",
        "Let's compute statistics such as mean and max dialogue length, turn count, and speaker count per dialogue."
    ]),
    create_cell("code", [
        "stats = get_dataset_statistics(dataset)",
        "stats_df = pd.DataFrame(stats).T",
        "print(stats_df.to_string())"
    ]),
    create_cell("markdown", [
        "### Speaker Distribution analysis",
        "We extract speaker details from dialogue turns and analyze speaker counts."
    ]),
    create_cell("code", [
        "train_df = pd.DataFrame(dataset['train'])",
        "speaker_counts = []",
        "for idx, row in train_df.iterrows():",
        "    speakers = extract_speakers(row['dialogue'])",
        "    speaker_counts.append(len(speakers))",
        "",
        "train_df['speaker_count'] = speaker_counts",
        "print('Speaker count summary:')",
        "print(train_df['speaker_count'].describe())"
    ]),
    create_cell("markdown", [
        "### Visualizations",
        "We generate: Length distribution, Speaker count distribution, and Cumulative distribution plots."
    ]),
    create_cell("code", [
        "train_df['dialogue_word_count'] = train_df['dialogue'].apply(lambda x: len(str(x).split()))",
        "train_df['summary_word_count'] = train_df['summary'].apply(lambda x: len(str(x).split()))",
        "",
        "fig1 = plot_length_distribution(train_df)",
        "fig2 = plot_speaker_distribution(speaker_counts)",
        "fig3 = plot_cumulative_length(train_df)",
        "print('All EDA plots saved successfully to results/plots/')"
    ]),
    create_cell("code", [
        "print('✅ 01_data_analysis.ipynb completed successfully')"
    ])
]

# ----------------------------------------------------
# 2. 02_preprocessing.ipynb
# ----------------------------------------------------
cells_02 = [
    create_cell("markdown", [
        "# Dialogue Summarization Internship - Week 1",
        "## Notebook 02: Text Preprocessing and Noise Analysis",
        "This notebook cleans dialogue transcripts, tokenizes text, removes speaker tags, identifies noise anomalies, and caches processed text for modeling."
    ]),
    create_cell("code", [
        "import os",
        "import sys",
        "from pathlib import Path",
        "import pandas as pd",
        "",
        "sys.path.append(str(Path(os.getcwd()).parent))",
        "from src.dataset_loader import load_samsum_dataset",
        "from src.preprocessing import (",
        "    preprocess_dataset, ",
        "    save_preprocessed_data, ",
        "    check_missing_values, ",
        "    analyze_noise,",
        "    get_word_frequency",
        ")",
        "from src.visualization import plot_top_words, plot_compression_scatter",
        "print('Preprocessing pipeline loaded.')"
    ]),
    create_cell("markdown", [
        "### Load Dataset"
    ]),
    create_cell("code", [
        "dataset = load_samsum_dataset()",
        "print('Dataset loaded.')"
    ]),
    create_cell("markdown", [
        "### Data Integrity and Noise Analysis"
    ]),
    create_cell("code", [
        "train_df = pd.DataFrame(dataset['train'])",
        "missing_report = check_missing_values(train_df)",
        "noise_report = analyze_noise(train_df)",
        "print('Missing Values Report:')",
        "for col, info in missing_report.items():",
        "    print(f' - {col}: {info}')",
        "print('\\nNoise Analysis Report:')",
        "for k, v in noise_report.items():",
        "    print(f' - {k}: {v}')"
    ]),
    create_cell("markdown", [
        "### Run Complete Preprocessing Pipeline",
        "We strip speaker prefixes, clean text, normalize whitespace, and count clean sentences & words."
    ]),
    create_cell("code", [
        "processed_splits = preprocess_dataset(dataset)",
        "print('Preprocessing completed for splits:', list(processed_splits.keys()))"
    ]),
    create_cell("markdown", [
        "### Analysis of Preprocessed Text: Top Words and Compression",
        "Let's identify the most frequent terms and plot dialogue-to-summary word count compression scatter."
    ]),
    create_cell("code", [
        "train_processed = processed_splits['train']",
        "top_words = get_word_frequency(train_processed['cleaned_dialogue'].tolist(), top_n=20)",
        "print('Top 20 words in train dialogues (no stopwords):', top_words)",
        "",
        "fig1 = plot_top_words(top_words)",
        "fig2 = plot_compression_scatter(train_processed)",
        "print('Preprocessed analysis plots generated successfully.')"
    ]),
    create_cell("markdown", [
        "### Save Cleaned Datasets"
    ]),
    create_cell("code", [
        "save_preprocessed_data(processed_splits)",
        "print('Saved clean datasets in data/processed/')"
    ]),
    create_cell("code", [
        "print('✅ 02_preprocessing.ipynb completed successfully')"
    ])
]

# ----------------------------------------------------
# 3. 03_baseline_models.ipynb
# ----------------------------------------------------
cells_03 = [
    create_cell("markdown", [
        "# Dialogue Summarization Internship - Week 1",
        "## Notebook 03: Rule-Based Baseline Models and Benchmarking",
        "This notebook loads the preprocessed data, executes rule-based baseline summarizers, evaluates them using standard ROUGE metrics and processing speed latency on 100 test samples, and saves benchmarks."
    ]),
    create_cell("code", [
        "import os",
        "import sys",
        "from pathlib import Path",
        "import pandas as pd",
        "",
        "sys.path.append(str(Path(os.getcwd()).parent))",
        "from src.config import PROCESSED_DIR, METRICS_DIR, N_EVAL_SAMPLES",
        "from src.metrics import evaluate_all_baselines, save_metrics_to_csv, find_best_worst_examples",
        "from src.visualization import plot_rouge_comparison, plot_latency_comparison",
        "print('Model evaluation libraries imported.')"
    ]),
    create_cell("markdown", [
        "### Load Preprocessed Test Split"
    ]),
    create_cell("code", [
        "test_path = PROCESSED_DIR / 'test_processed.csv'",
        "if not test_path.exists():",
        "    raise FileNotFoundError('Processed test dataset not found. Run Notebook 02 first.')",
        "test_df = pd.read_csv(test_path)",
        "print(f'Loaded test set of size {len(test_df)}.')"
    ]),
    create_cell("markdown", [
        "### Benchmarking Rule-based Baselines",
        f"We select the first {N_EVAL_SAMPLES} samples from the test set for baseline evaluation to ensure statistically valid, timely metrics."
    ]),
    create_cell("code", [
        "eval_df = test_df.head(N_EVAL_SAMPLES).copy()",
        "print(f'Evaluating on {len(eval_df)} test samples...')",
        "eval_results = evaluate_all_baselines(eval_df)",
        "print('Baselines successfully evaluated.')"
    ]),
    create_cell("markdown", [
        "### Aggregate and Save Performance Metrics",
        "We compile ROUGE-1/2/L and average latency into a report, saving it as CSV."
    ]),
    create_cell("code", [
        "metrics_df = save_metrics_to_csv(eval_results)",
        "print('Performance summary:')",
        "print(metrics_df.to_string())"
    ]),
    create_cell("markdown", [
        "### Qualitative Performance: Best and Worst Examples",
        "Let's look at the best and worst predictions from our Lead-3 baseline summarizer."
    ]),
    create_cell("code", [
        "lead3_data = eval_results['Lead-3 Sentences']",
        "examples = find_best_worst_examples(eval_df, lead3_data['predictions'], lead3_data['rougeL'], top_k=2)",
        "",
        "print('=== BEST PERFORMING LEAD-3 SAMPLES ===')",
        "for item in examples['best']:",
        "    print(f'\\n[Index {item[\"index\"]}] ROUGE-L: {item[\"rougeL\"]:.4f}')",
        "    print(f'Dialogue: {item[\"dialogue\"][:150]}...')",
        "    print(f'Reference Summary: {item[\"reference\"]}')",
        "    print(f'Predicted Summary: {item[\"prediction\"]}')",
        "",
        "print('\\n=== WORST PERFORMING LEAD-3 SAMPLES ===')",
        "for item in examples['worst']:",
        "    print(f'\\n[Index {item[\"index\"]}] ROUGE-L: {item[\"rougeL\"]:.4f}')",
        "    print(f'Dialogue: {item[\"dialogue\"][:150]}...')",
        "    print(f'Reference Summary: {item[\"reference\"]}')",
        "    print(f'Predicted Summary: {item[\"prediction\"]}')"
    ]),
    create_cell("markdown", [
        "### Visualization Benchmarks",
        "We plot comparative ROUGE metrics and latency across our baselines."
    ]),
    create_cell("code", [
        "fig1 = plot_rouge_comparison(metrics_df)",
        "fig2 = plot_latency_comparison(metrics_df)",
        "print('Baseline evaluation plots saved successfully to results/plots/')"
    ]),
    create_cell("code", [
        "print('✅ 03_baseline_models.ipynb completed successfully')"
    ])
]

notebooks = {
    "01_data_analysis.ipynb": cells_01,
    "02_preprocessing.ipynb": cells_02,
    "03_baseline_models.ipynb": cells_03
}

for name, cells in notebooks.items():
    notebook_dict = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3 (ipykernel)",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    
    save_path = notebooks_dir / name
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(notebook_dict, f, indent=1)
        
print("✅ notebooks generation completed successfully")
