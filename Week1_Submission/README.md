# Week 1: Dialogue Summarization Internship Project

## 🌟 Project Overview
Welcome to the **Dialogue Summarization Internship Project (Week 1)**. The objective of this project is to build an automated, professional-grade NLP pipeline that downloads, preprocesses, and evaluates rule-based baseline summarization methods on the **SAMSum dataset** (available on Kaggle).

In this first week, we establish the core infrastructure, perform Exploratory Data Analysis (EDA), establish baseline benchmarks (ROUGE scores & execution latency), build data visualizations, and construct a standardized distribution and packaging workflow.

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.10 or higher
- Kaggle Account (configured with `kaggle.json` API token)

### Step-by-Step Setup

1. **Clone or Extract the Project**
   Extract the package to your desired directory (e.g., `D:\Dialogue Summarization internshipd w1\`).

2. **Configure Kaggle Credentials**
   The pipeline downloads the dataset directly from Kaggle using `kagglehub`. Ensure that your Kaggle API credentials are set up. If you haven't done this:
   - Go to [Kaggle](https://www.kaggle.com/) -> Profile -> Settings -> **Create New Token**.
   - Download the token and place `kaggle.json` in your user directory:
     - **Windows**: `C:\Users\<Your-Username>\.kaggle\kaggle.json`
     - **Linux/Mac**: `~/.kaggle/kaggle.json`

3. **Install Dependencies**
   Run the following command to install all production-level dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Execution Pipeline

### Automated End-to-End Pipeline
To run the entire dataset analysis, preprocessing, visualization generation, model benchmarking, and package assembly, simply execute the master pipeline:
```bash
python run_week1.py
```
This script will sequentially:
1. Verify system dependencies.
2. Initialize directories.
3. Download the SAMSum dataset via Kaggle.
4. Conduct missing-value, noise, and token length distribution analyses.
5. Apply text normalizations and strip speaker tags.
6. Generate 7 production-grade visualization plots.
7. Benchmarking baseline model performance (ROUGE-1, ROUGE-2, ROUGE-L) and latency.
8. Structure the submission deliverable folders and generate `Week1_Submission.zip`.

---

## 📓 Notebook Guide
We provide three interactive Jupyter Notebooks inside the `notebooks/` directory. They can be executed independently:

1. **`01_data_analysis.ipynb`**
   - Covers downloading the SAMSum dataset.
   - Computes structural statistics (word count, sentence count, turn counts, speaker counts).
   - Generates distribution and cumulative probability plots.

2. **`02_preprocessing.ipynb`**
   - Showcases individual and dataset-wide preprocessors.
   - Filters dialogue noises and analyzes common word frequencies.
   - Caches clean tokenized results into `data/processed/`.

3. **`03_baseline_models.ipynb`**
   - Applies first sentence, last sentence, longest sentence, and Lead-3 summarizers.
   - Scores quality against references using NLTK and the ROUGE metrics suite.
   - Profiles millisecond latency performance per model.

---

## 📂 Project Structure

```
D:\Dialogue Summarization internshipd w1\
│
├── run_week1.py                # Master Orchestrator Pipeline Runner
├── requirements.txt            # Package Dependency List
├── generate_notebooks.py       # Helper Script for Notebook Building
│
├── src\                        # Package Modules
│   ├── __init__.py             # Package Initializer
│   ├── config.py               # Directories and System Configuration
│   ├── dataset_loader.py       # Kagglehub Download and Metrics Parser
│   ├── preprocessing.py        # Text Cleaners and Noise Filter
│   ├── tokenizer_utils.py      # Tokenizer Length Analyzer
│   ├── baseline_models.py      # Rule-based Summary Extractors
│   ├── metrics.py              # ROUGE Evaluators and Profiler
│   ├── visualization.py        # Beautiful Matplotlib/Seaborn Chart Builders
│   └── utils.py                # Seeds, Timers, and Zip Packagers
│
├── notebooks\                  # Interactive Notebooks
│   ├── 01_data_analysis.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_baseline_models.ipynb
│
├── data\                       # Data Storage
│   ├── raw\                    # Cached Raw Splits from Kaggle
│   ├── processed\              # Normalized Datasets for Modeling
│   └── interim\                # Working files
│
├── results\                    # Generated Assets
│   ├── plots\                  # 7 Required Visualization Charts (.png)
│   ├── metrics\                # Benchmarks CSV File (week1_baseline.csv)
│   ├── experiment_logs\        # Pipeline execution trace log (run.log)
│   └── predictions\            # Generated summary cache
│
└── Week1_Submission\           # Self-contained Deliverable Folder
```

---

## 📊 Benchmarks & Visualizations

Upon completing the pipeline execution, the system saves the performance matrix to `results/metrics/week1_baseline.csv` and outputs 7 distinct figures in `results/plots/`:

1. **`01_length_distribution.png`**: Histogram comparison between dialogue and summary word lengths.
2. **`02_speaker_distribution.png`**: Frequency bar plot of unique speakers per transcript.
3. **`03_top_words.png`**: Top 20 terms appearing inside dialogues (ignoring stopwords).
4. **`04_compression_scatter.png`**: Scatter distribution showing compression characteristics.
5. **`05_rouge_comparison.png`**: Bar chart comparing baseline models across ROUGE-1/2/L dimensions.
6. **`06_latency_comparison.png`**: Millisecond time benchmarking for all models.
7. **`07_cumulative_length.png`**: CDF plot of dialogue lengths with 90% and 95% percentiles.

---

## ✅ Completed Tasks Checklist

- [x] Create standardized project directory structure.
- [x] Configure Kaggle auto-download module using `kagglehub`.
- [x] Design standard preprocessing pipeline (NLTK sentence & word tokenizers, regex filters).
- [x] Implement tokenization token counts using fast HuggingFace `t5-small` tokenizers.
- [x] Implement 4 rule-based baseline summarizers.
- [x] Programmatically score baselines across standard ROUGE F1 Metrics.
- [x] Generate 7 high-DPI publication-ready visualization charts.
- [x] Set up robust logging, deterministic seeding, and profiling managers.
- [x] Programmatically construct notebooks.
- [x] Assemble fully runnable end-to-end master orchestrator pipeline (`run_week1.py`).
- [x] Create a zipped deliverable bundle (`Week1_Submission.zip`) for evaluation.

---

## 🎯 Next Week Goals
- Dive into **Transformer-based models** for dialogue summarization.
- Fine-tune pretrained sequence-to-sequence networks (e.g., T5, BART, Pegasus).
- Conduct advanced validation testing and learning-rate tuning.
- Benchmark fine-tuned models against the rule-based baselines from Week 1.
