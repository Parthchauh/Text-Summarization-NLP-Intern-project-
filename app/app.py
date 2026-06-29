"""
app/app.py
==========
Main Streamlit application for Dialogue Summarization.

Launch with::

    streamlit run app/app.py

The app provides four tabs:
  1. Interactive summarization with live ROUGE / cosine metrics
  2. Batch CSV evaluation
  3. Historical model performance (Week 1-3)
  4. Project information and references
"""

import os
import sys

# Prevent OpenMP duplicate-library crash on Windows (PyTorch + NumPy conflict)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# ---------------------------------------------------------------------------
# Ensure both the project root AND the app/ directory are on sys.path.
# When Streamlit runs "app/app.py", the script name 'app' shadows the
# package directory 'app/', so we must import 'utils' directly.
# ---------------------------------------------------------------------------
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_APP_DIR)
for _p in [_PROJECT_ROOT, _APP_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd
import plotly.express as px
import streamlit as st

from utils import (
    MODELS,
    load_model_with_fallback,
    generate_summary,
    compute_all_metrics,
    batch_evaluate,
    get_example_dialogues,
    format_dialogue_for_display,
    load_week3_results,
)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION  (must be the FIRST Streamlit call)
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Dialogue Summarizer | SAMSum",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════
# SESSION STATE  (initialise once, before any widget reads them)
# ═══════════════════════════════════════════════════════════════════════════
if "input_dialogue" not in st.session_state:
    st.session_state["input_dialogue"] = ""
if "reference_summary" not in st.session_state:
    st.session_state["reference_summary"] = ""


def _set_example(dialogue: str, reference: str) -> None:
    """Button callback — write example text into session state."""
    st.session_state["input_dialogue"] = dialogue
    st.session_state["reference_summary"] = reference


# ═══════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("💬 Dialogue Summarizer")
    st.caption(
        "Abstractive summarization of chat conversations "
        "using fine-tuned Transformers."
    )



# ═══════════════════════════════════════════════════════════════════════════
# MODEL LOADING  (cached — runs once per model_type)
# ═══════════════════════════════════════════════════════════════════════════
model_type = "t5" if model_choice == "T5-small" else "bart"

# Resolve local model path from the project tree
if model_type == "t5":
    # Prefer Week 3 fast checkpoint that has full weights on disk
    _candidates = [
        os.path.join(_PROJECT_ROOT, "Week3_Submission", "models", "t5_small_fast"),
        os.path.join(_PROJECT_ROOT, "models", "transformers", "t5_small_finetuned"),
        os.path.join(_PROJECT_ROOT, "models", "t5_small_finetuned"),
    ]
else:
    _candidates = [
        os.path.join(_PROJECT_ROOT, "models", "transformers", "bart_base_finetuned"),
        os.path.join(_PROJECT_ROOT, "models", "bart_base_finetuned"),
    ]

local_model_path = ""
for _cand in _candidates:
    if os.path.isfile(os.path.join(_cand, "config.json")):
        local_model_path = _cand
        break

# Fall-back: load_model_with_fallback handles missing path gracefully
model, tokenizer, model_source = load_model_with_fallback(
    local_model_path or _candidates[0], model_type
)

if model_source == "error":
    st.error(
        "❌ Failed to load the model. Check your internet connection "
        "(HuggingFace Hub download) or verify the local model path."
    )
    st.stop()

st.sidebar.success(f"Model loaded: **{model_source}**", icon="✅")


# ═══════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs(
    ["🔍 Summarize", "📊 Batch Evaluation", "📈 Model Performance", "📖 About"]
)

# ───────────────────────────────────────────────────────────────────────────
# TAB 1 — Interactive Summarization
# ───────────────────────────────────────────────────────────────────────────
with tab1:
    st.header("Generate Summary")

    # -- Example buttons ---------------------------------------------------
    st.markdown("##### 📋 Load Example")
    examples = get_example_dialogues()
    ex_cols = st.columns(len(examples))
    for idx, (col, ex) in enumerate(zip(ex_cols, examples)):
        col.button(
            ex["title"],
            key=f"ex_btn_{idx}",
            on_click=_set_example,
            args=(ex["dialogue"], ex["reference_summary"]),
            use_container_width=True,
        )

    # -- Input areas -------------------------------------------------------
    input_text = st.text_area(
        "Enter chat dialogue:",
        value=st.session_state["input_dialogue"],
        height=250,
        key="ta_dialogue",
    )

    ref_text = st.text_input(
        "Reference summary (optional — enables metrics):",
        value=st.session_state["reference_summary"],
        key="ti_reference",
    )

    # -- Generate button ---------------------------------------------------
    if st.button("✨ Generate Summary", type="primary", key="btn_generate"):
        if not input_text.strip():
            st.warning("Please enter a dialogue to summarize.")
        else:
            with st.spinner(f"Generating summary using {model_choice}..."):
                result = generate_summary(
                    dialogue=input_text,
                    model=model,
                    tokenizer=tokenizer,
                    model_type=model_type,
                    num_beams=num_beams,
                    max_new_tokens=max_new_tokens,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                )

            st.success("Generation complete!")

            # Layout: summary on the left, stats on the right
            col_main, col_side = st.columns([2, 1])

            with col_main:
                st.markdown("### Generated Summary")
                st.info(result["summary"])

                if ref_text.strip():
                    st.markdown("### Reference Summary")
                    st.success(ref_text)

                    st.markdown("### Evaluation Metrics")
                    metrics = compute_all_metrics(result["summary"], ref_text)
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("ROUGE-1", f"{metrics['ROUGE-1']:.2f}")
                    m2.metric("ROUGE-2", f"{metrics['ROUGE-2']:.2f}")
                    m3.metric("ROUGE-L", f"{metrics['ROUGE-L']:.2f}")
                    m4.metric("Cosine Sim", f"{metrics['Cosine Similarity']:.4f}")

            with col_side:
                st.markdown("### Model Stats")
                st.write(f"**Source:** `{model_source}`")
                st.write(f"**Latency:** `{result['latency_ms']} ms`")
                st.write(f"**Input tokens:** `{result['input_tokens']}`")
                st.write(f"**Output tokens:** `{result['output_tokens']}`")

                st.markdown("### Dialogue Preview")
                st.markdown(
                    format_dialogue_for_display(input_text),
                    unsafe_allow_html=True,
                )

# ───────────────────────────────────────────────────────────────────────────
# TAB 2 — Batch Evaluation
# ───────────────────────────────────────────────────────────────────────────
with tab2:
    st.header("Batch CSV Evaluation")
    st.markdown(
        "Upload a CSV with **`dialogue`** and **`summary`** columns "
        "to evaluate the model over many examples at once."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file", type=["csv"], key="csv_uploader"
    )

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)

            # Normalise column names (case-insensitive match)
            col_map = {}
            for c in df_upload.columns:
                cl = c.lower()
                if "dialogue" in cl:
                    col_map[c] = "dialogue"
                elif "summary" in cl or "abstract" in cl:
                    col_map[c] = "summary"
            df_upload = df_upload.rename(columns=col_map)

            if "dialogue" not in df_upload.columns or "summary" not in df_upload.columns:
                st.error(
                    "CSV must contain columns named `dialogue` and `summary` "
                    "(case-insensitive)."
                )
            else:
                st.write(f"Loaded **{len(df_upload)}** rows. Preview:")
                st.dataframe(df_upload[["dialogue", "summary"]].head(3))

                if st.button("▶️ Run Batch Evaluation", type="primary", key="btn_batch"):
                    with st.spinner(f"Evaluating {len(df_upload)} samples with {model_choice}..."):
                        eval_df = batch_evaluate(
                            dialogues=df_upload["dialogue"].astype(str).tolist(),
                            references=df_upload["summary"].astype(str).tolist(),
                            model=model,
                            tokenizer=tokenizer,
                            model_type=model_type,
                        )

                    st.success("Batch evaluation complete!")

                    # Average metrics
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Avg ROUGE-1", f"{eval_df['ROUGE-1'].mean():.2f}")
                    c2.metric("Avg ROUGE-2", f"{eval_df['ROUGE-2'].mean():.2f}")
                    c3.metric("Avg ROUGE-L", f"{eval_df['ROUGE-L'].mean():.2f}")
                    c4.metric("Avg Cosine Sim", f"{eval_df['Cosine Similarity'].mean():.4f}")

                    # Results table
                    st.subheader("Per-Sample Results")
                    st.dataframe(eval_df, use_container_width=True)

                    # Distribution chart
                    st.subheader("ROUGE Score Distribution")
                    melted = (
                        eval_df[["ROUGE-1", "ROUGE-2", "ROUGE-L"]]
                        .reset_index()
                        .melt(id_vars="index", var_name="Metric", value_name="Score")
                    )
                    fig = px.box(
                        melted, x="Metric", y="Score",
                        color="Metric", points="all",
                        title="Per-Sample ROUGE Distribution",
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Download button
                    csv_bytes = eval_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download Results CSV",
                        csv_bytes,
                        file_name="batch_evaluation_results.csv",
                        mime="text/csv",
                        key="btn_download_csv",
                    )

        except Exception as exc:
            st.error(f"Error processing CSV: {exc}")

# ───────────────────────────────────────────────────────────────────────────
# TAB 3 — Historical Model Performance
# ───────────────────────────────────────────────────────────────────────────
with tab3:
    st.header("Model Performance — Weeks 1 to 3")
    st.markdown(
        "The table below tracks the progressive improvement from "
        "rule-based baselines (Week 1) to transformer fine-tuning (Week 3)."
    )

    results_df = load_week3_results()
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    # Grouped bar chart
    fig = px.bar(
        results_df,
        x="Model",
        y=["ROUGE-1", "ROUGE-2", "ROUGE-L"],
        barmode="group",
        title="ROUGE Score Comparison (Week 1 Baselines vs Week 3 T5)",
        labels={"value": "ROUGE Score", "variable": "Metric"},
    )
    fig.update_layout(xaxis_tickangle=-25, legend_title_text="Metric")
    st.plotly_chart(fig, use_container_width=True)

    # Improvement callout
    best_r1 = results_df["ROUGE-1"].max()
    worst_r1 = results_df["ROUGE-1"].min()
    st.metric(
        "ROUGE-1 Improvement (best vs worst)",
        f"{best_r1:.2f}",
        delta=f"+{best_r1 - worst_r1:.2f}",
    )

    # Training curve image (if exists from Week 3)
    training_curve = os.path.join(_PROJECT_ROOT, "results", "plots", "05_rouge_comparison.png")
    if os.path.isfile(training_curve):
        st.subheader("ROUGE Comparison Plot (from Week 1)")
        st.image(training_curve, use_container_width=True)

    st.markdown(
        """
        ### Architecture Notes
        | Model | Params | Prefix Required | Source |
        |-------|--------|-----------------|--------|
        | T5-small | 60 M | `"summarize: "` | [Raffel et al., 2020](https://arxiv.org/abs/1910.10683) |
        | BART-base | 139 M | None | [Lewis et al., 2020](https://arxiv.org/abs/1910.13461) |
        """
    )

# ───────────────────────────────────────────────────────────────────────────
# TAB 4 — About
# ───────────────────────────────────────────────────────────────────────────
with tab4:
    st.header("About This Project")

    st.markdown(
        """
        ### Dialogue Summarization for Chat Conversations
        This project builds an end-to-end pipeline for **abstractive
        summarization** of human chat conversations, developed over
        a 6-week NLP internship.

        ---

        ### Dataset — SAMSum Corpus
        | Split | Samples |
        |-------|---------|
        | Train | 14,732 |
        | Validation | 818 |
        | Test | 819 |

        The SAMSum corpus (Gliwa et al., 2019) contains messenger-like
        conversations with linguist-written summaries.

        ---

        ### Team
        | College ID | Role |
        |-----------|------|
        | 24CE122 | NLP Intern |
        | 24CE142 | NLP Intern |
        | D25CE149 | NLP Intern |

        ---

        ### References
        1. Gliwa, B. et al. (2019). *SAMSum Corpus: A Human-annotated
           Dialogue Dataset for Abstractive Summarization.*
           [arXiv:1911.12237](https://arxiv.org/abs/1911.12237)
        2. Raffel, C. et al. (2020). *Exploring the Limits of Transfer
           Learning with a Unified Text-to-Text Transformer.*
           [arXiv:1910.10683](https://arxiv.org/abs/1910.10683)
        3. [HuggingFace Transformers](https://huggingface.co/docs/transformers)
        4. [Streamlit Documentation](https://docs.streamlit.io)
        """
    )
