# 💬 Dialogue Summarization for Chat Conversations

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32.0-FF4B4B?logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 Project Overview

An end-to-end NLP system that generates **concise abstractive summaries** of human chat conversations using fine-tuned T5 and BART transformers. Built over a 6-week internship, the project spans EDA, classical baselines, transformer fine-tuning, ablation studies, and a production-ready **Streamlit web application** for interactive and batch evaluation.

---

## 🏆 Results

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Notes |
|-------|---------|---------|---------|-------|
| First Sentence (W1) | 15.49 | 5.21 | 13.19 | Extractive baseline |
| Last Sentence (W1) | 10.08 | 3.57 | 8.98 | Extractive baseline |
| Longest Sentence (W1) | 19.22 | 6.94 | 16.20 | Extractive baseline |
| Lead-3 (W1) | 21.87 | 8.22 | 17.81 | Best rule-based baseline |
| **T5-small Fine-tuned (W3)** | **38.65** | **15.70** | **31.74** | **Best model (fast CPU run)** |

> Full Colab training targets: ROUGE-1 ≈ 42–45, ROUGE-2 ≈ 19–21

---

## 🚀 Live Demo

**[Launch on Streamlit Cloud →](https://your-app-name.streamlit.app)**

> The app supports single-dialogue summarization with live ROUGE metrics, bulk CSV evaluation, and historical performance charts.

*(Replace the URL above after deploying to Streamlit Community Cloud.)*

---

## 📁 Project Structure

```text
D:\Dialogue Summarization internshipd w1\
├── app/                          # Week 5 — Streamlit web app
│   ├── app.py                    #   Main UI (4 tabs)
│   ├── utils.py                  #   ML inference & metrics helpers
│   └── components/               #   UI component package
├── data/
│   ├── raw/                      # Original SAMSum CSVs
│   └── processed/                # Cleaned data for training
├── models/                       # Saved model checkpoints
├── notebooks/                    # Jupyter experiment notebooks
│   ├── 01_data_analysis.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_models.ipynb
│   └── 10_streamlit_demo.ipynb   # Week 5 app demo notebook
├── results/
│   ├── plots/                    # Visualisation PNGs
│   └── metrics/                  # CSV / JSON metric dumps
├── src/                          # Core library modules
│   ├── baseline_models.py
│   ├── config.py
│   ├── metrics.py
│   └── preprocessing.py
├── Week1_Submission/             # Weeks 1-5 submission bundles
├── Week2_Submission/
├── Week3_Submission/
├── Week4_Submission/
├── Week5_Submission/
├── run_app.py                    # One-click app launcher
├── requirements.txt              # Pinned dependencies
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/dialogue-summarization.git
cd dialogue-summarization

# 2. Create a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
python run_app.py
# — or directly —
streamlit run app/app.py
```

> **Note:** If no local fine-tuned model is found, the app automatically downloads the base `t5-small` from HuggingFace Hub.

---

## 🧠 Model Architecture

### T5-small (60 M parameters)
- Casts summarization as a text-to-text task using the prefix `"summarize: "`
- Fine-tuned with `Seq2SeqTrainer` over the SAMSum dataset
- Generates up to 128 tokens via beam search (num_beams=4)

### BART-base (139 M parameters)
- Denoising autoencoder pre-training (no task prefix needed)
- Alternative architecture for comparison

---

## 📊 Dataset

The **SAMSum Corpus** (Gliwa et al., 2019) contains messenger-like conversations with human-written summaries.

| Split | Samples |
|-------|---------|
| Train | 14,732 |
| Validation | 818 |
| Test | 819 |
| **Total** | **16,369** |

---

## 🗓️ 6-Week Project Timeline

- [x] **Week 1** — EDA & rule-based baselines (Lead-3, First/Last/Longest sentence)
- [x] **Week 2** — TF-IDF & classical ML baselines
- [x] **Week 3** — Transformer fine-tuning (T5-small, BART-base)
- [x] **Week 4** — Ablation studies, error analysis & data augmentation
- [x] **Week 5** — Streamlit web app, evaluation dashboard & GitHub portfolio
- [ ] **Week 6** — Final report, presentation & deployment

---

## 📹 Demo Video

*(Add a GIF or YouTube link demonstrating the Streamlit app.)*

---

## 🤝 Acknowledgements

- **College IDs:** 24CE122 · 24CE142 · D25CE149
- **Dataset:** [SAMSum Corpus](https://arxiv.org/abs/1911.12237) — Gliwa, B. et al. (2019)
- **Framework:** [HuggingFace Transformers](https://huggingface.co/) · [Streamlit](https://streamlit.io/)
- **Model:** [T5 — Raffel et al. (2020)](https://arxiv.org/abs/1910.10683)
