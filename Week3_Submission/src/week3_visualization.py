"""
week3_visualization.py
======================
Plotting utilities for Week 3 transformer experiments.

Generates 6 plots:
1. BART training curve (loss + ROUGE)
2. T5 training curve
3. ROUGE progression across all 3 weeks
4. Beam vs sampling comparison
5. Length vs ROUGE scatter
6. Qualitative examples table
"""

import os
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path

PLOT_DPI = 150
WEEK3_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = WEEK3_ROOT / "results" / "plots"

# Premium colour palette
COLORS = {
    "bart": "#2196F3",
    "t5": "#FF9800",
    "w1": "#9E9E9E",
    "w2": "#FFC107",
    "w3_bart": "#2196F3",
    "w3_t5": "#FF9800",
    "loss": "#E53935",
    "rouge": "#43A047",
}

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)


def _ensure_dir():
    os.makedirs(str(PLOTS_DIR), exist_ok=True)


# ------------------------------------------------------------------
# 1. Training curve (dual axis: loss + ROUGE)
# ------------------------------------------------------------------

def plot_training_curve(
    history: list,
    model_label: str = "BART",
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Plot train loss and validation ROUGE-2 per epoch.

    Parameters
    ----------
    history : list of dict
        Each dict has: epoch, train_loss, eval_loss, rouge1, rouge2, rougeL.
    model_label : str
        Label for the plot title.
    save_path : str
        Output path. If None, auto-generates.
    """
    _ensure_dir()
    if not history:
        return None

    df = pd.DataFrame(history)
    epochs = df["epoch"].values

    fig, ax1 = plt.subplots(figsize=(9, 5))

    # Loss on left axis
    color_loss = COLORS["loss"]
    ax1.set_xlabel("Epoch", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Loss", fontsize=12, fontweight="bold", color=color_loss)

    if "train_loss" in df.columns and df["train_loss"].notna().any():
        ax1.plot(epochs, df["train_loss"], "o-", color=color_loss,
                 linewidth=2, markersize=6, label="Train Loss")
    if "eval_loss" in df.columns and df["eval_loss"].notna().any():
        ax1.plot(epochs, df["eval_loss"], "s--", color="#EF5350",
                 linewidth=2, markersize=6, alpha=0.7, label="Val Loss")
    ax1.tick_params(axis="y", labelcolor=color_loss)
    ax1.legend(loc="upper left", fontsize=9)

    # ROUGE on right axis
    ax2 = ax1.twinx()
    color_rouge = COLORS["rouge"]
    ax2.set_ylabel("ROUGE-2 Score", fontsize=12, fontweight="bold", color=color_rouge)
    if "rouge2" in df.columns and df["rouge2"].notna().any():
        ax2.plot(epochs, df["rouge2"], "D-", color=color_rouge,
                 linewidth=2.5, markersize=7, label="Val ROUGE-2")
    ax2.tick_params(axis="y", labelcolor=color_rouge)
    ax2.legend(loc="upper right", fontsize=9)

    ax1.set_xticks(epochs)
    plt.title(f"{model_label} — Training Curve", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()

    save_path = save_path or str(PLOTS_DIR / f"{model_label.lower()}_training_curve.png")
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 2. ROUGE progression across weeks
# ------------------------------------------------------------------

def plot_rouge_progression(
    comparison_df: pd.DataFrame,
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Grouped bar chart: ROUGE-1/2/L across W1 best, W2 best, BART, T5.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        Must have columns: Model, ROUGE-1, ROUGE-2, ROUGE-L.
    """
    _ensure_dir()
    if comparison_df.empty:
        return None

    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    models = comparison_df["Model"].tolist()

    x = np.arange(len(metrics))
    n_models = len(models)
    width = 0.8 / n_models

    palette = sns.color_palette("Set2", n_models)

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, (_, row) in enumerate(comparison_df.iterrows()):
        vals = [row[m] for m in metrics]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=row["Model"],
                      color=palette[i], edgecolor="gray", linewidth=0.5)
        for bar, val in zip(bars, vals):
            if pd.notna(val) and val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xlabel("Metric", fontsize=12, fontweight="bold")
    ax.set_ylabel("Score (0-100)", fontsize=12, fontweight="bold")
    ax.set_title("ROUGE Score Progression — Week 1 → 2 → 3", fontsize=14, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0, max(comparison_df[metrics].max().max() + 10, 60))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    save_path = save_path or str(PLOTS_DIR / "rouge_progression_w1_w2_w3.png")
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 3. Beam vs sampling comparison
# ------------------------------------------------------------------

def plot_beam_vs_sampling(
    strategy_df: pd.DataFrame,
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Bar chart comparing decoding strategies on ROUGE-2 and generation speed.

    Parameters
    ----------
    strategy_df : pd.DataFrame
        Must have columns: Strategy, ROUGE-2, Avg_Time_ms.
    """
    _ensure_dir()
    if strategy_df.empty:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    palette = sns.color_palette("viridis", len(strategy_df))

    # ROUGE-2 bars
    bars1 = ax1.bar(strategy_df["Strategy"], strategy_df["ROUGE-2"],
                    color=palette, edgecolor="gray", linewidth=0.5)
    for bar, val in zip(bars1, strategy_df["ROUGE-2"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_ylabel("ROUGE-2", fontsize=12, fontweight="bold")
    ax1.set_title("ROUGE-2 by Strategy", fontsize=13, fontweight="bold")
    ax1.set_xticklabels(strategy_df["Strategy"], rotation=15, ha="right", fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    # Speed bars
    bars2 = ax2.bar(strategy_df["Strategy"], strategy_df["Avg_Time_ms"],
                    color=palette, edgecolor="gray", linewidth=0.5)
    for bar, val in zip(bars2, strategy_df["Avg_Time_ms"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.0f}ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Avg Time (ms/sample)", fontsize=12, fontweight="bold")
    ax2.set_title("Generation Latency", fontsize=13, fontweight="bold")
    ax2.set_xticklabels(strategy_df["Strategy"], rotation=15, ha="right", fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    plt.suptitle("Decoding Strategy Comparison — BART Fine-tuned",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    save_path = save_path or str(PLOTS_DIR / "beam_vs_sampling_comparison.png")
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 4. Length vs ROUGE scatter
# ------------------------------------------------------------------

def plot_length_vs_rouge(
    dialogues: list,
    predictions: list,
    references: list,
    tokenizer=None,
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Scatter plot: dialogue token length vs. ROUGE-L of prediction.

    Parameters
    ----------
    dialogues : list of str
    predictions : list of str
    references : list of str
    tokenizer : optional tokenizer for token counting (else word count).
    """
    _ensure_dir()
    from .week3_metrics import _get_rouge

    rouge = _get_rouge()

    # Compute per-sample ROUGE-L
    lengths = []
    rougeL_scores = []
    for d, p, r in zip(dialogues, predictions, references):
        if tokenizer:
            tok_len = len(tokenizer.encode(d, truncation=False))
        else:
            tok_len = len(d.split())
        lengths.append(tok_len)

        result = rouge.compute(predictions=[p], references=[r])
        rougeL_scores.append(result["rougeL"] * 100)

    df = pd.DataFrame({"length": lengths, "rougeL": rougeL_scores})
    df["quartile"] = pd.qcut(df["length"], q=4, labels=["Q1 (short)", "Q2", "Q3", "Q4 (long)"])

    fig, ax = plt.subplots(figsize=(9, 6))
    palette = {"Q1 (short)": "#4CAF50", "Q2": "#2196F3", "Q3": "#FF9800", "Q4 (long)": "#F44336"}
    for q, color in palette.items():
        mask = df["quartile"] == q
        ax.scatter(df.loc[mask, "length"], df.loc[mask, "rougeL"],
                   c=color, label=q, alpha=0.6, s=30, edgecolors="gray", linewidth=0.3)

    # Trend line
    z = np.polyfit(df["length"], df["rougeL"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df["length"].min(), df["length"].max(), 100)
    ax.plot(x_line, p(x_line), "--", color="gray", linewidth=1.5, alpha=0.7, label="Trend")

    ax.set_xlabel("Dialogue Length (tokens)", fontsize=12, fontweight="bold")
    ax.set_ylabel("ROUGE-L", fontsize=12, fontweight="bold")
    ax.set_title("Dialogue Length vs. ROUGE-L — BART Fine-tuned", fontsize=14, fontweight="bold", pad=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    save_path = save_path or str(PLOTS_DIR / "length_vs_rouge_scatter.png")
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 5. Qualitative examples
# ------------------------------------------------------------------

def plot_qualitative_examples(
    dialogues: list,
    references: list,
    bart_preds: list,
    t5_preds: list = None,
    n_good: int = 2,
    n_bad: int = 3,
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Create a qualitative comparison table as a figure.

    Picks top-N best and bottom-N worst by ROUGE-L, showing
    dialogue snippet, gold summary, and model outputs.
    """
    _ensure_dir()
    from .week3_metrics import _get_rouge

    rouge = _get_rouge()

    # Compute per-sample ROUGE-L for BART
    scores = []
    for p, r in zip(bart_preds, references):
        result = rouge.compute(predictions=[p], references=[r])
        scores.append(result["rougeL"] * 100)

    indices = np.argsort(scores)
    good_idx = indices[-n_good:][::-1]
    bad_idx = indices[:n_bad]
    selected = list(good_idx) + list(bad_idx)

    # Also save as text
    text_path = save_path.replace(".png", ".txt") if save_path else str(PLOTS_DIR / "qualitative_examples.txt")
    lines = ["=" * 100, "QUALITATIVE EXAMPLES — BART Fine-tuned", "=" * 100, ""]

    for rank, idx in enumerate(selected):
        tag = "✅ GOOD" if rank < n_good else "❌ FAILURE"
        lines.append(f"--- Example {rank+1} ({tag}) | ROUGE-L: {scores[idx]:.1f} ---")
        lines.append(f"DIALOGUE: {dialogues[idx][:300]}...")
        lines.append(f"GOLD:     {references[idx]}")
        lines.append(f"BART:     {bart_preds[idx]}")
        if t5_preds:
            lines.append(f"T5:       {t5_preds[idx]}")
        lines.append("")

    os.makedirs(os.path.dirname(text_path), exist_ok=True)
    with open(text_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # Create figure with table
    fig, ax = plt.subplots(figsize=(16, max(4, len(selected) * 1.8)))
    ax.axis("off")

    headers = ["#", "Type", "ROUGE-L", "Gold Summary", "BART Output"]
    cell_text = []
    for rank, idx in enumerate(selected):
        tag = "GOOD" if rank < n_good else "FAIL"
        cell_text.append([
            str(rank + 1),
            tag,
            f"{scores[idx]:.1f}",
            textwrap.shorten(references[idx], width=60, placeholder="..."),
            textwrap.shorten(bart_preds[idx], width=60, placeholder="..."),
        ])

    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        cellLoc="left",
        loc="center",
        colWidths=[0.04, 0.06, 0.08, 0.41, 0.41],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.8)

    # Style header
    for j in range(len(headers)):
        cell = table[0, j]
        cell.set_facecolor("#2196F3")
        cell.set_text_props(color="white", fontweight="bold")

    # Color good/bad rows
    for i in range(len(cell_text)):
        color = "#E8F5E9" if i < n_good else "#FFEBEE"
        for j in range(len(headers)):
            table[i + 1, j].set_facecolor(color)

    plt.title("Qualitative Examples — Best & Worst BART Predictions",
              fontsize=13, fontweight="bold", pad=20)
    fig.tight_layout()

    save_path = save_path or str(PLOTS_DIR / "qualitative_examples.png")
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig
