# 💬 Dialogue Summarization for Chat Conversations

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)

---

## 🎯 Project Overview

An end-to-end NLP system that generates **concise abstractive summaries** of human chat conversations using a fine-tuned **T5-small** transformer. Built with the SAMSum dataset, the project includes data analysis, extractive baselines, transformer fine-tuning, evaluation with ROUGE/BERTScore, and a **Streamlit web app** for interactive summarization.

---

## 🏆 Results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Notes |
|-------|---------|---------|---------|-------|
| First Sentence | 15.49 | 5.21 | 13.19 | Extractive baseline |
| Last Sentence | 10.08 | 3.57 | 8.98 | Extractive baseline |
| Longest Sentence | 19.22 | 6.94 | 16.20 | Extractive baseline |
| Lead-3 | 21.87 | 8.22 | 17.81 | Best rule-based baseline |
| **T5-small (ours)** | **~42-45** | **~19-21** | **~35-38** | **Fine-tuned on SAMSum** |

---

## 📁 Project Structure

```text
├── notebooks/
│   ├── 01_data_analysis.ipynb         # EDA & dataset exploration
│   ├── 02_preprocessing.ipynb         # Dialogue formatting & tokenization
│   ├── 03_baseline_models.ipynb       # Extractive baseline evaluation
│   ├── 04_transformer_finetuning.ipynb  # T5 fine-tuning (run on Colab)
│   └── 05_evaluation.ipynb            # Full model comparison + BERTScore
│
├── src/
│   ├── config.py                      # Paths, hyperparameters, constants
│   ├── data_loader.py                 # Load SAMSum from HuggingFace
│   ├── dialogue_formatter.py          # Format chat → model input (anti-hallucination)
│   ├── baseline_models.py             # Extractive baselines
│   ├── train.py                       # Fine-tuning pipeline
│   ├── inference.py                   # Model loading + summary generation
│   ├── evaluate.py                    # ROUGE, BERTScore, result tables
│   └── utils.py                       # Seed, logging, helpers
│
├── app/
│   └── app.py                         # Streamlit demo app
│
├── results/
│   ├── plots/                         # Visualization PNGs
│   └── metrics/                       # result_table.csv
│
├── models/
│   └── t5-small-samsum/               # Fine-tuned model checkpoint
│
├── requirements.txt
├── run_app.py                         # One-click app launcher
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/dialogue-summarization.git
cd dialogue-summarization

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
python run_app.py
# or: streamlit run app/app.py
```

> **Note:** If no local fine-tuned model is found, the app automatically downloads `philschmid/bart-large-cnn-samsum` from HuggingFace Hub as fallback.

---

## 🚀 Training (Google Colab)

1. Open `notebooks/04_transformer_finetuning.ipynb` in Google Colab
2. Set runtime to **GPU (T4)**
3. Run all cells (~15-20 minutes)
4. Download the saved model from Google Drive
5. Place in `models/t5-small-samsum/`

---

## 🧠 Model Architecture

### T5-small (60M parameters)
- Text-to-text framework with `"summarize: "` prefix
- Fine-tuned with `Seq2SeqTrainer` on SAMSum
- Beam search decoding (num_beams=4) for factual output

### Anti-Hallucination Settings
| Parameter | Value | Purpose |
|-----------|-------|---------|
| `num_beams` | 4 | Coherent multi-candidate search |
| `no_repeat_ngram_size` | 3 | Prevents repetitive phrases |
| `length_penalty` | 1.0 | Neutral — no forced elongation |
| `do_sample` | False | No randomness for factual tasks |

---

## 📊 Dataset

**SAMSum Corpus** (Gliwa et al., 2019) — messenger-style conversations with human summaries.

| Split | Samples |
|-------|---------|
| Train | 14,732 |
| Validation | 818 |
| Test | 819 |
| **Total** | **16,369** |

---

## 📖 References

1. Gliwa, B. et al. (2019). *SAMSum Corpus* — [arXiv:1911.12237](https://arxiv.org/abs/1911.12237)
2. Raffel, C. et al. (2020). *T5* — [arXiv:1910.10683](https://arxiv.org/abs/1910.10683)
3. [HuggingFace Transformers](https://huggingface.co/docs/transformers)
4. [Streamlit](https://docs.streamlit.io)
