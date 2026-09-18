"""
app/app.py
==========
Streamlit demo app for Dialogue Summarization.

Launch: streamlit run app/app.py

Features:
  Tab 1 — Interactive summarization with live ROUGE metrics
  Tab 2 — Evaluation dashboard (result_table.csv + charts)
  Tab 3 — Project information and references
"""

import os
import sys
import time

# Prevent OpenMP duplicate-library crash on Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add project root to path
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_APP_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from src.inference import load_model, summarize
from src.evaluate import compute_rouge
from src.dialogue_formatter import validate_format, format_dialogue_for_display

# ═══════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Dialogue Summarizer | SAMSum",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════
# SESSION STATE
# ═══════════════════════════════════════════════════════════════════
if "input_dialogue" not in st.session_state:
    st.session_state["input_dialogue"] = ""
if "reference_summary" not in st.session_state:
    st.session_state["reference_summary"] = ""


def _set_example(dialogue: str, reference: str):
    st.session_state["input_dialogue"] = dialogue
    st.session_state["reference_summary"] = reference


# ═══════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("💬 Dialogue Summarizer")
    st.caption("Abstractive summarization of chat conversations using fine-tuned T5/BART.")

    st.markdown("---")
    st.subheader("⚙️ Generation Parameters")

    num_beams = st.slider("Beam Width", min_value=1, max_value=8, value=4,
                          help="More beams = more coherent but slower. 4 is recommended.")
    max_new_tokens = st.slider("Max Output Tokens", min_value=32, max_value=256, value=128,
                               help="Maximum number of tokens in the summary.")
    no_repeat_ngram = st.slider("No-Repeat N-gram", min_value=0, max_value=5, value=3,
                                help="Block repeated n-grams of this size. 3 is recommended.")
    length_penalty = st.slider("Length Penalty", min_value=0.5, max_value=3.0, value=1.0, step=0.1,
                               help="1.0 = neutral. >1.5 forces longer output (may hallucinate).")
    repetition_penalty = st.slider("Repetition Penalty", min_value=1.0, max_value=2.0, value=1.2, step=0.1,
                                   help="Penalizes repeated tokens. 1.2 is a mild penalty.")

# ═══════════════════════════════════════════════════════════════════
# MODEL LOADING
# ═══════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading model... (first time takes 2-3 minutes)")
def _load_model():
    return load_model()

model, tokenizer, model_source, model_type = _load_model()
st.sidebar.success(f"✅ Model: **{model_source}**")

# ═══════════════════════════════════════════════════════════════════
# EXAMPLE DIALOGUES
# ═══════════════════════════════════════════════════════════════════
EXAMPLES = [
    {
        "title": "📱 Meeting",
        "dialogue": "Hannah: Hey, do you have Betty's number?\nAmanda: Lemme check\nAmanda: Sorry, can't find it.\nAmanda: Ask Larry, he knows her better.\nHannah: I don't have Larry's number either.\nAmanda: I'll text him and ask for it.\nHannah: Thanks!",
        "reference": "Hannah needs Betty's number. Amanda can't find it and will ask Larry for it.",
    },
    {
        "title": "🍕 Weekend",
        "dialogue": "Mike: What are you guys doing this weekend?\nAnna: I was thinking of going hiking on Saturday.\nTom: I have to work on Saturday, unfortunately.\nMike: Let's grab dinner on Sunday evening then?\nAnna: Sounds perfect.\nTom: I'm in! Where should we go?\nMike: How about that new Italian place downtown?\nAnna: Great idea!",
        "reference": "Mike, Anna, and Tom will have dinner at the new Italian place on Sunday. Anna plans to go hiking on Saturday. Tom has to work.",
    },
    {
        "title": "💼 Work Task",
        "dialogue": "Manager: Who can take care of the client report by Friday?\nAlice: I'm swamped with the database migration.\nBob: I have some bandwidth. Send me the details.\nManager: Thanks Bob. I'll email the brief tonight.\nBob: No problem, I'll start first thing tomorrow.",
        "reference": "Bob will handle the client report due Friday because Alice is busy with the database migration.",
    },
    {
        "title": "🛒 Errands",
        "dialogue": "Mom: Can you pick up milk and eggs on your way home?\nKevin: Yeah, I'm leaving the gym in 10 minutes.\nMom: Maybe grab a loaf of bread too, if they have fresh ones.\nKevin: Got it. Anything else?\nMom: That's all, thanks!\nKevin: No problem, be home in 20.",
        "reference": "Kevin will buy milk, eggs, and possibly bread on his way home from the gym.",
    },
    {
        "title": "🖥️ Tech Help",
        "dialogue": "User: My laptop screen keeps freezing when I open Chrome.\nSupport: Have you tried clearing the browser cache?\nUser: Not yet, how do I do that?\nSupport: Go to Settings, Privacy, then Clear Browsing Data.\nUser: Let me try... It worked! No more freezing.\nSupport: Great. If it happens again, try updating your drivers.\nUser: Thanks for the help!",
        "reference": "User's screen was freezing in Chrome. Support suggested clearing the browser cache, which fixed it.",
    },
]


def format_dialogue_for_display(text: str) -> str:
    """Convert dialogue to styled HTML."""
    lines = text.strip().split("\n")
    html = "<div style='background:#f0f2f6;padding:12px;border-radius:8px;font-size:0.92em;line-height:1.6;'>"
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if ":" in line:
            speaker, text_part = line.split(":", 1)
            html += f"<b>{speaker.strip()}:</b>{text_part}<br>"
        else:
            html += f"{line}<br>"
    html += "</div>"
    return html


# ═══════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(
    ["🔍 Summarize", "📊 Evaluation Dashboard", "📖 About"]
)

# ─── TAB 1: Interactive Summarization ───────────────────────────
with tab1:
    st.header("Generate Summary")

    # Example buttons
    st.markdown("##### 📋 Load Example")
    ex_cols = st.columns(len(EXAMPLES))
    for idx, (col, ex) in enumerate(zip(ex_cols, EXAMPLES)):
        col.button(
            ex["title"], key=f"ex_{idx}",
            on_click=_set_example,
            args=(ex["dialogue"], ex["reference"]),
            use_container_width=True,
        )

    # Input areas
    input_text = st.text_area(
        "Enter chat dialogue:",
        value=st.session_state["input_dialogue"],
        height=250, key="ta_dialogue",
    )
    ref_text = st.text_input(
        "Reference summary (optional — enables ROUGE metrics):",
        value=st.session_state["reference_summary"],
        key="ti_reference",
    )

    # Generate
    if st.button("✨ Generate Summary", type="primary", key="btn_gen"):
        if not input_text.strip():
            st.warning("Please enter a dialogue to summarize.")
        else:
            with st.spinner("Generating summary..."):
                result = summarize(
                    dialogue=input_text,
                    model=model,
                    tokenizer=tokenizer,
                    model_type=model_type,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                    no_repeat_ngram_size=no_repeat_ngram,
                    length_penalty=length_penalty,
                    repetition_penalty=repetition_penalty,
                )

            st.success("Generation complete!")

            col_main, col_side = st.columns([2, 1])

            with col_main:
                st.markdown("### 📝 Generated Summary")
                st.info(result["summary"])

                if ref_text.strip():
                    st.markdown("### 📌 Reference Summary")
                    st.success(ref_text)

                    st.markdown("### 📊 Evaluation Metrics")
                    metrics = compute_rouge(result["summary"], ref_text)
                    m1, m2, m3 = st.columns(3)
                    m1.metric("ROUGE-1", f"{metrics['ROUGE-1']:.2f}")
                    m2.metric("ROUGE-2", f"{metrics['ROUGE-2']:.2f}")
                    m3.metric("ROUGE-L", f"{metrics['ROUGE-L']:.2f}")

            with col_side:
                st.markdown("### ⚡ Model Stats")
                st.write(f"**Source:** `{model_source}`")
                st.write(f"**Latency:** `{result['latency_ms']} ms`")
                st.write(f"**Input tokens:** `{result['input_tokens']}`")
                st.write(f"**Output tokens:** `{result['output_tokens']}`")

                st.markdown("### 💬 Dialogue Preview")
                st.markdown(
                    format_dialogue_for_display(input_text),
                    unsafe_allow_html=True,
                )

# ─── TAB 2: Evaluation Dashboard ───────────────────────────────
with tab2:
    st.header("Model Evaluation Dashboard")

    # Try to load result_table.csv
    result_csv = os.path.join(_PROJECT_ROOT, "results", "metrics", "result_table.csv")

    if os.path.isfile(result_csv):
        results_df = pd.read_csv(result_csv)
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        # Bar chart
        numeric_cols = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
        plot_df = results_df.copy()
        for col in numeric_cols:
            plot_df[col] = pd.to_numeric(plot_df[col], errors="coerce")
        plot_df = plot_df.dropna(subset=numeric_cols)

        if not plot_df.empty:
            fig = px.bar(
                plot_df, x="Model", y=numeric_cols,
                barmode="group",
                title="ROUGE Score Comparison — All Models",
                labels={"value": "ROUGE Score", "variable": "Metric"},
            )
            fig.update_layout(xaxis_tickangle=-20, legend_title_text="Metric")
            st.plotly_chart(fig, use_container_width=True)

            # Improvement callout
            best_r1 = plot_df["ROUGE-1"].max()
            worst_r1 = plot_df["ROUGE-1"].min()
            st.metric(
                "ROUGE-1 Improvement (best vs worst)",
                f"{best_r1:.2f}",
                delta=f"+{best_r1 - worst_r1:.2f}",
            )

        # Download
        csv_bytes = results_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download result_table.csv", csv_bytes,
            file_name="result_table.csv", mime="text/csv",
        )
    else:
        st.info(
            "📊 No results found yet. Run the evaluation notebook "
            "(05_evaluation.ipynb) to generate `results/metrics/result_table.csv`."
        )

    # Batch upload evaluation
    st.markdown("---")
    st.subheader("📁 Upload Custom CSV for Evaluation")
    st.caption("CSV must have `dialogue` and `summary` columns.")

    uploaded = st.file_uploader("Choose CSV", type=["csv"], key="csv_upload")
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            # Normalize columns
            col_map = {}
            for c in df_up.columns:
                cl = c.lower()
                if "dialogue" in cl or "dialog" in cl:
                    col_map[c] = "dialogue"
                elif "summary" in cl or "abstract" in cl:
                    col_map[c] = "summary"
            df_up = df_up.rename(columns=col_map)

            if "dialogue" not in df_up.columns or "summary" not in df_up.columns:
                st.error("CSV must contain `dialogue` and `summary` columns.")
            else:
                st.write(f"Loaded **{len(df_up)}** rows:")
                st.dataframe(df_up[["dialogue", "summary"]].head(3))

                if st.button("▶️ Run Evaluation", type="primary", key="btn_batch"):
                    with st.spinner(f"Evaluating {len(df_up)} samples..."):
                        rows = []
                        for _, row in df_up.iterrows():
                            result = summarize(
                                str(row["dialogue"]), model, tokenizer, model_type
                            )
                            metrics = compute_rouge(result["summary"], str(row["summary"]))
                            rows.append({
                                "Dialogue": str(row["dialogue"])[:100] + "...",
                                "Reference": str(row["summary"]),
                                "Prediction": result["summary"],
                                "Latency (ms)": result["latency_ms"],
                                **metrics,
                            })
                        eval_df = pd.DataFrame(rows)

                    st.success("Evaluation complete!")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Avg ROUGE-1", f"{eval_df['ROUGE-1'].mean():.2f}")
                    c2.metric("Avg ROUGE-2", f"{eval_df['ROUGE-2'].mean():.2f}")
                    c3.metric("Avg ROUGE-L", f"{eval_df['ROUGE-L'].mean():.2f}")

                    st.dataframe(eval_df, use_container_width=True)

                    csv_bytes = eval_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Results", csv_bytes,
                        file_name="batch_evaluation.csv", mime="text/csv",
                    )
        except Exception as e:
            st.error(f"Error: {e}")

# ─── TAB 3: About ──────────────────────────────────────────────
with tab3:
    st.header("About This Project")
    st.markdown("""
    ### Dialogue Summarization for Chat Conversations

    An end-to-end NLP system that generates **concise abstractive summaries**
    of human chat conversations using fine-tuned T5 transformers.

    ---

    ### Dataset — SAMSum Corpus
    | Split | Samples |
    |-------|---------|
    | Train | 14,732 |
    | Validation | 818 |
    | Test | 819 |
    | **Total** | **16,369** |

    The SAMSum corpus (Gliwa et al., 2019) contains messenger-like
    conversations with linguist-written summaries.

    ---

    ### Model Architecture

    | Model | Params | Input Format |
    |-------|--------|-------------|
    | T5-small (fine-tuned) | 60M | `"summarize: Speaker: text"` |
    | BART-large-CNN-SAMSum | 406M | Raw dialogue (no prefix) |

    ---

    ### Anti-Hallucination Decoding
    | Parameter | Value | Why |
    |-----------|-------|-----|
    | `num_beams` | 4 | Coherent beam search |
    | `no_repeat_ngram_size` | 3 | Prevents repetitive output |
    | `length_penalty` | 1.0 | Neutral — avoids forcing long text |
    | `repetition_penalty` | 1.2 | Mild token repetition penalty |
    | `do_sample` | False | No randomness for factual tasks |

    ---

    ### References
    1. Gliwa, B. et al. (2019). *SAMSum Corpus* — [arXiv:1911.12237](https://arxiv.org/abs/1911.12237)
    2. Raffel, C. et al. (2020). *T5* — [arXiv:1910.10683](https://arxiv.org/abs/1910.10683)
    3. [HuggingFace Transformers](https://huggingface.co/docs/transformers)
    4. [Streamlit](https://docs.streamlit.io)
    """)
