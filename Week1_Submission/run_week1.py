import os
import sys
import shutil
import time
from pathlib import Path
import pandas as pd

# Core imports check
print("Step 1: Verifying imports...")
try:
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import nltk
    from nltk.corpus import stopwords
    import kagglehub
    import transformers
    import torch
    import rouge_score
    import sklearn
    import tqdm
    import nbformat
    import tabulate
    import plotly
    import streamlit
except ImportError as e:
    print(f"❌ Missing dependency: {e.name}")
    print("Please install all required libraries using: pip install -r requirements.txt")
    sys.exit(1)

# Import our modular code
try:
    from src.config import (
        setup_directories,
        RAW_DIR,
        PROCESSED_DIR,
        PLOTS_DIR,
        METRICS_DIR,
        LOGS_DIR,
        SUBMISSION_ROOT,
        N_EVAL_SAMPLES
    )
    from src.dataset_loader import (
        load_samsum_dataset, 
        get_dataset_statistics, 
        save_dataset_to_csv,
        extract_speakers
    )
    from src.preprocessing import (
        preprocess_dataset,
        save_preprocessed_data,
        check_missing_values,
        analyze_noise,
        get_word_frequency
    )
    from src.tokenizer_utils import (
        get_hf_tokenizer,
        count_tokens,
        analyze_token_lengths,
        check_truncation_impact
    )
    from src.baseline_models import run_all_baselines
    from src.metrics import evaluate_all_baselines, save_metrics_to_csv
    from src.visualization import (
        plot_length_distribution,
        plot_speaker_distribution,
        plot_top_words,
        plot_compression_scatter,
        plot_rouge_comparison,
        plot_latency_comparison,
        plot_cumulative_length
    )
    from src.utils import (
        set_random_seed,
        timer_context,
        print_section_header,
        write_run_log,
        copy_files_for_submission,
        create_submission_zip
    )
except ImportError as e:
    print(f"❌ Custom import error: {e}")
    sys.exit(1)

def main():
    set_random_seed(42)
    write_run_log("Pipeline run started.")
    
    # 2. Setup directories
    print_section_header("Setup Directories")
    with timer_context("Directory Setup"):
        setup_directories()
        
    # Generate Notebooks programmatically first to ensure they exist
    print_section_header("Generate Notebooks")
    with timer_context("Jupyter Notebook Generation"):
        import subprocess
        script_path = Path("generate_notebooks.py")
        if script_path.exists():
            subprocess.run([sys.executable, str(script_path)], check=True)
            print("Notebook files built successfully.")
        else:
            print("WARNING: generate_notebooks.py not found in root directory!")
            
    # 3. Load dataset
    print_section_header("Dataset Loading")
    with timer_context("Load SAMSum Dataset"):
        dataset = load_samsum_dataset()
        print(f"Successfully loaded splits: {list(dataset.keys())}")
        for split, data in dataset.items():
            print(f" - {split}: {len(data)} samples")
            
    # 4. Save raw CSVs
    print_section_header("Save Raw CSVs")
    with timer_context("Save Raw Splits"):
        save_dataset_to_csv(dataset, RAW_DIR)
        print(f"Raw CSV split files written to {RAW_DIR}")
        
    # 5. Missing value analysis
    print_section_header("Missing Value Analysis")
    train_df = pd.DataFrame(dataset["train"])
    with timer_context("Analyze Missing Values"):
        missing_stats = check_missing_values(train_df)
        write_run_log(f"Missing stats: {missing_stats}")
        for col, stats in missing_stats.items():
            print(f"Column '{col}': Null count = {stats['null_values']}, Empty String count = {stats['empty_strings']}")
            
    # 6. Noise analysis
    print_section_header("Noise Analysis")
    with timer_context("Analyze Dataset Noise"):
        noise_stats = analyze_noise(train_df)
        write_run_log(f"Noise stats: {noise_stats}")
        for k, v in noise_stats.items():
            print(f" - {k.replace('_', ' ').title()}: {v}")
            
    # 7. Dataset Statistics
    print_section_header("Dataset Statistics")
    with timer_context("Compute Structural Statistics"):
        stats = get_dataset_statistics(dataset)
        stats_df = pd.DataFrame(stats).T
        print(stats_df.to_string())
        write_run_log(f"Dataset stats: {stats}")
        
    # 8. Top Word Analysis
    print_section_header("Top Words Analysis")
    with timer_context("Analyze Top Words"):
        # Combine train dialogues
        train_texts = [d["dialogue"] for d in dataset["train"]]
        word_freqs = get_word_frequency(train_texts, top_n=50)
        print("Top 10 frequent terms (excluding stopwords):")
        for i, (w, count) in enumerate(word_freqs[:10]):
            print(f"  {i+1}. {w} ({count})")
            
    # 9. Tokenizer & Truncation Analysis
    print_section_header("Tokenizer and Truncation Analysis")
    with timer_context("Tokenizer Analysis"):
        print("Loading T5 Tokenizer...")
        tokenizer = get_hf_tokenizer()
        print("Analyzing length distribution...")
        token_stats = analyze_token_lengths(train_df, column="dialogue", tokenizer=tokenizer)
        print(f"Dialogue Token lengths - Mean: {token_stats['mean']:.1f} | Max: {token_stats['max']} | P95: {token_stats['p95']:.1f}")
        truncation_stats = check_truncation_impact(train_df, column="dialogue", max_len=512, tokenizer=tokenizer)
        print(f"Truncation Impact: {truncation_stats['truncated_count']} samples truncated ({truncation_stats['truncated_percentage']:.2f}%)")
        write_run_log(f"Token stats: {token_stats}")
        write_run_log(f"Truncation stats: {truncation_stats}")

    # 10. Preprocessing & Save Processed CSVs
    print_section_header("Text Preprocessing")
    with timer_context("Preprocess Entire Dataset"):
        preprocessed_splits = preprocess_dataset(dataset)
        save_preprocessed_data(preprocessed_splits, PROCESSED_DIR)
        print(f"Processed datasets saved in {PROCESSED_DIR}")
        
    # 11. Generate 7 plots
    print_section_header("Visualizations Generation")
    with timer_context("Generate 7 Required Plots"):
        # Plot 1: Length Distribution
        plot_length_distribution(preprocessed_splits["train"])
        
        # Plot 2: Speaker Distribution
        speaker_counts = []
        for d in dataset["train"]:
            speaker_counts.append(len(extract_speakers(d["dialogue"])))
        plot_speaker_distribution(speaker_counts)
        
        # Plot 3: Top Words
        plot_top_words(word_freqs)
        
        # Plot 4: Compression Scatter
        plot_compression_scatter(preprocessed_splits["train"])
        
        # Plot 7: Cumulative Length Plot
        plot_cumulative_length(preprocessed_splits["train"])
        
        print("Dataset characteristic visualizations written successfully.")
        
    # 12. Evaluate baselines on 100 test samples
    print_section_header("Baseline Model Evaluation")
    eval_df = preprocessed_splits["test"].head(N_EVAL_SAMPLES).copy()
    print(f"Selecting first {N_EVAL_SAMPLES} samples from the processed test set for evaluation.")
    
    with timer_context("Evaluate 4 Baseline Models"):
        eval_results = evaluate_all_baselines(eval_df)
        print("Baselines evaluated successfully.")
        
    # 13. Save metrics CSV
    print_section_header("Save Metrics")
    with timer_context("Compile and Save Performance Benchmarks"):
        metrics_df = save_metrics_to_csv(eval_results, METRICS_DIR / "week1_baseline.csv")
        print("\nEvaluation Performance Matrix:")
        print(metrics_df.to_string(index=False))
        write_run_log(f"Performance metrics: {eval_results}")
        
    # 14. Generate evaluation plots (Plot 5 & 6)
    with timer_context("Generate Benchmark Plots"):
        # Plot 5: ROUGE comparison
        plot_rouge_comparison(metrics_df)
        # Plot 6: Latency comparison
        plot_latency_comparison(metrics_df)
        print("Model benchmark plots written successfully.")
        
    # 15. Create Deliverable packaging
    print_section_header("Submission Packaging")
    with timer_context("Package Week 1 Deliverables"):
        copy_files_for_submission()
        print(f"Deliverable source files populated in {SUBMISSION_ROOT}")
        zip_path = create_submission_zip()
        print(f"📦 Successfully created submission package: {zip_path.name}")
        write_run_log("Submission package zipped successfully.")
        
    print("\n" + "=" * 60)
    print(" WEEK 1 COMPLETE ✅")
    print("=" * 60 + "\n")
    
if __name__ == "__main__":
    main()
