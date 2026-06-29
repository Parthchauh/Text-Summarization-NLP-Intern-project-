"""
src/visualization.py
====================
Production-grade visualization module for the SAMSum Dialogue Summarization Project.
Generates 7 publication-quality PNG plots saved to results/plots/.

All functions return the matplotlib Figure object for optional notebook display.
"""

import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd
import numpy as np

try:
    from src.config import PLOTS_DIR, PLOT_DPI
except ImportError:
    from config import PLOTS_DIR, PLOT_DPI

# ── Global Style ─────────────────────────────────────────────────────────────
_AVAILABLE_STYLES = plt.style.available
_STYLE = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in _AVAILABLE_STYLES else "ggplot"
plt.style.use(_STYLE)

sns.set_theme(
    style="whitegrid",
    palette="muted",
    font_scale=1.05,
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "#f8f9fa",
        "grid.color": "#e0e0e0",
    },
)

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 15,
    "figure.titleweight": "bold",
    "savefig.dpi": PLOT_DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc",
})

# ── Palette constants ─────────────────────────────────────────────────────────
_BLUE   = "#4A90D9"
_TEAL   = "#45C4B0"
_CORAL  = "#E05C5C"
_PURPLE = "#7B68EE"
_AMBER  = "#F5A623"
_GREENS = "#2ECC71"

def _save(fig: plt.Figure, filename: str, save_dir: Path) -> plt.Figure:
    """Helper: create dir, save figure, close it, return it."""
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(save_dir / filename)
    plt.close(fig)
    return fig

# ── Plot 1: Length Distribution ───────────────────────────────────────────────
def plot_length_distribution(
    df: pd.DataFrame,
    diag_col: str = "dialogue_word_count",
    sum_col: str = "summary_word_count",
    save_dir: Path = PLOTS_DIR,
) -> plt.Figure:
    """Plot 1 — Histogram comparison of dialogue vs. summary word-count distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Word-Count Length Distributions", y=1.01)

    for ax, col, color, label in [
        (axes[0], diag_col, _BLUE,  "Dialogue"),
        (axes[1], sum_col,  _TEAL,  "Summary"),
    ]:
        sns.histplot(df[col], kde=True, color=color, ax=ax, bins=35, line_kws={"linewidth": 2})
        mean_val = df[col].mean()
        ax.axvline(mean_val, color="#E05C5C", linestyle="--", linewidth=1.5,
                   label=f"Mean: {mean_val:.0f} words")
        ax.set_title(f"{label} Word-Count Distribution")
        ax.set_xlabel("Word Count")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=9)

    plt.tight_layout()
    return _save(fig, "01_length_distribution.png", save_dir)

# ── Plot 2: Speaker Distribution ─────────────────────────────────────────────
def plot_speaker_distribution(
    speaker_counts: list,
    save_dir: Path = PLOTS_DIR,
) -> plt.Figure:
    """Plot 2 — Bar chart of unique-speaker count per dialogue."""
    fig, ax = plt.subplots(figsize=(10, 5))
    unique_vals, counts = np.unique(speaker_counts, return_counts=True)
    palette = sns.color_palette("viridis", n_colors=len(unique_vals))

    # Fix Future warnings by using hue and legend=False
    sns.barplot(x=unique_vals, y=counts, hue=unique_vals, palette=palette, dodge=False, legend=False, edgecolor="white", ax=ax, linewidth=0.8, zorder=3)
    
    ax.grid(axis="y", zorder=0)

    for i, cnt in enumerate(counts):
        ax.text(
            i,
            cnt + max(counts) * 0.01,
            f"{cnt:,}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_title("Distribution of Unique Speakers per Dialogue")
    ax.set_xlabel("Number of Unique Speakers")
    ax.set_ylabel("Number of Dialogues")
    plt.tight_layout()
    return _save(fig, "02_speaker_distribution.png", save_dir)

# ── Plot 3: Top Words ─────────────────────────────────────────────────────────
def plot_top_words(
    word_freqs: list,
    save_dir: Path = PLOTS_DIR,
) -> plt.Figure:
    """Plot 3 — Horizontal bar chart of top 20 most frequent non-stopwords."""
    top_n = word_freqs[:20]
    words  = [w for w, _ in top_n][::-1]
    counts = [c for _, c in top_n][::-1]
    palette = sns.color_palette("rocket_r", n_colors=len(words))

    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(x=counts, y=words, hue=words, palette=palette, dodge=False, legend=False, edgecolor="white", ax=ax, linewidth=0.5, zorder=3)
    ax.grid(axis="x", zorder=0)

    for i, cnt in enumerate(counts):
        ax.text(
            cnt + max(counts) * 0.005,
            i,
            f"{cnt:,}",
            va="center", ha="left", fontsize=8.5,
        )

    ax.set_title("Top 20 Frequent Words in Dialogues (Stopwords Excluded)")
    ax.set_xlabel("Frequency Count")
    ax.set_ylabel("Word")
    ax.set_xlim(0, max(counts) * 1.12)
    plt.tight_layout()
    return _save(fig, "03_top_words.png", save_dir)

# ── Plot 4: Compression Scatter ───────────────────────────────────────────────
def plot_compression_scatter(
    df: pd.DataFrame,
    diag_col: str = "dialogue_word_count",
    sum_col: str  = "summary_word_count",
    save_dir: Path = PLOTS_DIR,
) -> plt.Figure:
    """Plot 4 — Scatter plot of dialogue length vs. summary length (compression ratio)."""
    ratio = (df[sum_col] / df[diag_col].replace(0, 1)).clip(upper=1.0)
    fig, ax = plt.subplots(figsize=(10, 7))
    sc = ax.scatter(
        df[diag_col], df[sum_col],
        c=ratio, cmap="coolwarm_r",
        alpha=0.5, s=18, edgecolors="none", zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Compression Ratio (summary / dialogue)", fontsize=10)

    # Trend line
    x_range = np.linspace(df[diag_col].min(), df[diag_col].max(), 200)
    mean_ratio = float(ratio.mean())
    ax.plot(x_range, x_range * mean_ratio, color=_CORAL, linewidth=1.8,
            linestyle="--", label=f"Mean ratio: {mean_ratio:.2%}", zorder=4)

    ax.set_title("Dialogue Length vs. Summary Length — Compression Analysis")
    ax.set_xlabel("Dialogue Word Count")
    ax.set_ylabel("Summary Word Count")
    ax.legend(fontsize=9)
    plt.tight_layout()
    return _save(fig, "04_compression_scatter.png", save_dir)

# ── Plot 5: ROUGE Comparison ──────────────────────────────────────────────────
def plot_rouge_comparison(
    metrics_df: pd.DataFrame,
    save_dir: Path = PLOTS_DIR,
) -> plt.Figure:
    """Plot 5 — Grouped bar chart comparing ROUGE-1/2/L across all baselines."""
    melted = metrics_df.melt(
        id_vars="Method",
        value_vars=["ROUGE-1", "ROUGE-2", "ROUGE-L"],
        var_name="Metric",
        value_name="F1 Score",
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(
        data=melted, x="Method", y="F1 Score", hue="Metric",
        palette={"ROUGE-1": _BLUE, "ROUGE-2": _TEAL, "ROUGE-L": _PURPLE},
        edgecolor="white", linewidth=0.6, ax=ax,
    )

    for p in ax.patches:
        val = p.get_height()
        if val > 0.002:
            ax.annotate(
                f"{val:.3f}",
                (p.get_x() + p.get_width() / 2, val + 0.003),
                ha="center", va="bottom", fontsize=7.5, color="#333333",
            )

    ax.set_title("ROUGE F1 Score Comparison Across Baseline Models")
    ax.set_xlabel("Baseline Method")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, min(1.0, melted["F1 Score"].max() * 1.25))
    ax.legend(title="Metric", fontsize=9, title_fontsize=9)
    plt.tight_layout()
    return _save(fig, "05_rouge_comparison.png", save_dir)

# ── Plot 6: Latency Comparison ────────────────────────────────────────────────
def plot_latency_comparison(
    metrics_df: pd.DataFrame,
    save_dir: Path = PLOTS_DIR,
) -> plt.Figure:
    """Plot 6 — Bar chart of average inference latency (ms) per baseline."""
    palette = sns.color_palette("crest", n_colors=len(metrics_df))
    fig, ax = plt.subplots(figsize=(10, 5))
    
    sns.barplot(
        data=metrics_df,
        x="Method",
        y="Avg_Latency_ms",
        hue="Method",
        palette=palette,
        dodge=False,
        legend=False,
        edgecolor="white",
        linewidth=0.8,
        ax=ax,
        zorder=3
    )
    ax.grid(axis="y", zorder=0)

    for i, val in enumerate(metrics_df["Avg_Latency_ms"]):
        ax.text(
            i,
            val + metrics_df["Avg_Latency_ms"].max() * 0.01,
            f"{val:.3f} ms",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )

    ax.set_title("Average Inference Latency per Baseline Method")
    ax.set_xlabel("Baseline Method")
    ax.set_ylabel("Average Latency (ms)")
    plt.tight_layout()
    return _save(fig, "06_latency_comparison.png", save_dir)

# ── Plot 7: Cumulative Length CDF ─────────────────────────────────────────────
def plot_cumulative_length(
    df: pd.DataFrame,
    diag_col: str = "dialogue_word_count",
    save_dir: Path = PLOTS_DIR,
) -> plt.Figure:
    """Plot 7 — Empirical CDF of dialogue word lengths with percentile markers."""
    sorted_lens = np.sort(df[diag_col].dropna().values)
    cdf = np.arange(1, len(sorted_lens) + 1) / len(sorted_lens)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(sorted_lens, cdf, color=_BLUE, linewidth=2, label="CDF")
    ax.fill_between(sorted_lens, cdf, alpha=0.12, color=_BLUE)

    for pct, color, ls in [(50, _GREENS, "-."), (90, _AMBER, "--"), (95, _CORAL, ":")]:
        val = np.percentile(sorted_lens, pct)
        ax.axvline(val, color=color, linestyle=ls, linewidth=1.5,
                   label=f"P{pct}: {int(val)} words")
        ax.axhline(pct / 100, color=color, linestyle=ls, linewidth=0.8, alpha=0.5)

    ax.set_title("Cumulative Distribution of Dialogue Word Counts")
    ax.set_xlabel("Dialogue Word Count")
    ax.set_ylabel("Cumulative Probability")
    ax.set_ylim(-0.02, 1.04)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.legend(fontsize=9)
    plt.tight_layout()
    return _save(fig, "07_cumulative_length.png", save_dir)

if __name__ == "__main__":
    print("✅ src/visualization.py completed successfully")
