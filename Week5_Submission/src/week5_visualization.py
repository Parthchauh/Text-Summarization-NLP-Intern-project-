"""
week5_visualization.py
======================
Visualization module for Week 5 — Evaluation & Comparison.

Generates publication-quality plots with a dark theme:
  1. Cross-week ROUGE bar chart (W1 → W5 progression)
  2. Per-sample ROUGE distribution (histograms / boxplots)
  3. Error type breakdown (pie/bar chart)
  4. Length analysis (pred vs ref length scatter)
  5. Radar chart (multi-metric comparison)
  6. Bootstrap confidence interval plot
  7. Qualitative examples table (rendered as image)
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# ── Dark theme config ──────────────────────────────────────────────────────
DARK_BG       = "#0f0f14"
CARD_BG       = "#1a1a24"
TEXT_COLOR    = "#e0e0e0"
ACCENT_BLUE   = "#4fc3f7"
ACCENT_GREEN  = "#66bb6a"
ACCENT_ORANGE = "#ffa726"
ACCENT_PURPLE = "#ba68c8"
ACCENT_RED    = "#ef5350"
ACCENT_CYAN   = "#26c6da"
ACCENT_PINK   = "#f06292"
GRID_COLOR    = "#2a2a3a"

PALETTE = [ACCENT_BLUE, ACCENT_GREEN, ACCENT_ORANGE, ACCENT_PURPLE, ACCENT_RED, ACCENT_CYAN, ACCENT_PINK]

plt.rcParams.update({
    "figure.facecolor":    DARK_BG,
    "axes.facecolor":      CARD_BG,
    "axes.edgecolor":      GRID_COLOR,
    "axes.labelcolor":     TEXT_COLOR,
    "text.color":          TEXT_COLOR,
    "xtick.color":         TEXT_COLOR,
    "ytick.color":         TEXT_COLOR,
    "grid.color":          GRID_COLOR,
    "grid.alpha":          0.3,
    "font.family":         "sans-serif",
    "font.size":           11,
    "axes.titlesize":      14,
    "axes.labelsize":      12,
    "legend.facecolor":    CARD_BG,
    "legend.edgecolor":    GRID_COLOR,
    "legend.fontsize":     10,
    "savefig.facecolor":   DARK_BG,
    "savefig.bbox":        "tight",
    "savefig.dpi":         150,
})


def _save(fig, name: str, plots_dir: Path):
    """Save figure and close."""
    path = plots_dir / name
    fig.savefig(str(path))
    plt.close(fig)
    logger.info("  Saved plot: %s", path)


# ═══════════════════════════════════════════════════════════════════════════
#  1. Cross-Week ROUGE Progression Bar Chart
# ═══════════════════════════════════════════════════════════════════════════

def plot_cross_week_comparison(
    results_df: pd.DataFrame,
    plots_dir: Path,
    filename: str = "week5_cross_week_comparison.png",
):
    """
    Grouped bar chart showing ROUGE-1, 2, L across all weeks.

    results_df must have columns: Model, ROUGE-1, ROUGE-2, ROUGE-L
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    models = results_df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.25

    r1 = results_df["ROUGE-1"].values
    r2 = results_df["ROUGE-2"].values
    rl = results_df["ROUGE-L"].values

    bars1 = ax.bar(x - width, r1, width, label="ROUGE-1", color=ACCENT_BLUE, alpha=0.9, edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x,         r2, width, label="ROUGE-2", color=ACCENT_GREEN, alpha=0.9, edgecolor="white", linewidth=0.5)
    bars3 = ax.bar(x + width, rl, width, label="ROUGE-L", color=ACCENT_ORANGE, alpha=0.9, edgecolor="white", linewidth=0.5)

    # Value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.5,
                f"{h:.1f}", ha="center", va="bottom", fontsize=8, color=TEXT_COLOR,
            )

    ax.set_xlabel("Model / Week")
    ax.set_ylabel("ROUGE Score")
    ax.set_title("📊 Cross-Week ROUGE Comparison (W1 → W5)", fontweight="bold", fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=9)
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(r1.max(), r2.max(), rl.max()) * 1.15)

    fig.tight_layout()
    _save(fig, filename, plots_dir)


# ═══════════════════════════════════════════════════════════════════════════
#  2. Per-Sample ROUGE Distribution (Boxplot + Strip)
# ═══════════════════════════════════════════════════════════════════════════

def plot_rouge_distribution(
    per_sample_df: pd.DataFrame,
    plots_dir: Path,
    model_name: str = "Best Model",
    filename: str = "week5_rouge_distribution.png",
):
    """
    Box plots of per-sample ROUGE-1, ROUGE-2, ROUGE-L with overlaid jitter.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    colors = [ACCENT_BLUE, ACCENT_GREEN, ACCENT_ORANGE]

    for ax, metric, color in zip(axes, metrics, colors):
        data = per_sample_df[metric].values
        bp = ax.boxplot(
            data, patch_artist=True, widths=0.5,
            boxprops=dict(facecolor=color, alpha=0.4, edgecolor=color),
            whiskerprops=dict(color=color),
            capprops=dict(color=color),
            medianprops=dict(color="white", linewidth=2),
            flierprops=dict(marker="o", markerfacecolor=ACCENT_RED, markersize=3, alpha=0.5),
        )

        # Jitter overlay
        jitter = np.random.normal(1, 0.04, size=len(data))
        ax.scatter(jitter, data, alpha=0.15, s=8, color=color)

        ax.set_title(metric, fontweight="bold")
        ax.set_ylabel("Score")
        ax.set_xticklabels([model_name])
        ax.grid(axis="y", alpha=0.3)

        # Stats annotation
        stats_text = f"μ={np.mean(data):.1f}\nσ={np.std(data):.1f}\nmed={np.median(data):.1f}"
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color=TEXT_COLOR,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK_BG, edgecolor=GRID_COLOR, alpha=0.8))

    fig.suptitle(f"📈 Per-Sample ROUGE Distribution — {model_name}", fontweight="bold", fontsize=14)
    fig.tight_layout()
    _save(fig, filename, plots_dir)


# ═══════════════════════════════════════════════════════════════════════════
#  3. Error Type Breakdown
# ═══════════════════════════════════════════════════════════════════════════

def plot_error_breakdown(
    error_counts: Dict[str, int],
    plots_dir: Path,
    filename: str = "week5_error_breakdown.png",
):
    """Donut chart of error type frequencies."""
    fig, ax = plt.subplots(figsize=(8, 8))

    labels = list(error_counts.keys())
    values = list(error_counts.values())
    colors_map = {
        "good": ACCENT_GREEN,
        "hallucination": ACCENT_RED,
        "truncation": ACCENT_ORANGE,
        "repetition": ACCENT_PURPLE,
    }
    colors = [colors_map.get(l, ACCENT_CYAN) for l in labels]

    wedges, texts, autotexts = ax.pie(
        values, labels=labels, colors=colors, autopct="%1.1f%%",
        startangle=90, pctdistance=0.78,
        wedgeprops=dict(width=0.4, edgecolor=DARK_BG, linewidth=2),
        textprops=dict(color=TEXT_COLOR, fontsize=12),
    )
    for at in autotexts:
        at.set_fontsize(10)
        at.set_color("white")
        at.set_fontweight("bold")

    ax.set_title("🔍 Error Type Breakdown", fontweight="bold", fontsize=15)
    fig.tight_layout()
    _save(fig, filename, plots_dir)


# ═══════════════════════════════════════════════════════════════════════════
#  4. Length Analysis Scatter
# ═══════════════════════════════════════════════════════════════════════════

def plot_length_analysis(
    pred_lens: List[int],
    ref_lens: List[int],
    plots_dir: Path,
    filename: str = "week5_length_analysis.png",
):
    """Scatter plot of prediction length vs reference length with diagonal."""
    fig, ax = plt.subplots(figsize=(9, 8))

    ax.scatter(ref_lens, pred_lens, alpha=0.3, s=15, color=ACCENT_BLUE, edgecolors="none")

    # Perfect line
    max_len = max(max(pred_lens), max(ref_lens))
    ax.plot([0, max_len], [0, max_len], "--", color=ACCENT_ORANGE, linewidth=2, label="Ideal (pred = ref)")

    ax.set_xlabel("Reference Length (words)")
    ax.set_ylabel("Prediction Length (words)")
    ax.set_title("📏 Prediction vs Reference Length", fontweight="bold", fontsize=14)
    ax.legend()
    ax.grid(alpha=0.3)

    # Stats
    ratio = np.mean([p / max(r, 1) for p, r in zip(pred_lens, ref_lens)])
    ax.text(0.05, 0.95, f"Avg ratio: {ratio:.2f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=11,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=CARD_BG, edgecolor=GRID_COLOR))

    fig.tight_layout()
    _save(fig, filename, plots_dir)


# ═══════════════════════════════════════════════════════════════════════════
#  5. Radar Chart (Multi-Metric Comparison)
# ═══════════════════════════════════════════════════════════════════════════

def plot_radar_chart(
    models: Dict[str, Dict[str, float]],
    plots_dir: Path,
    filename: str = "week5_radar_chart.png",
):
    """
    Radar chart comparing multiple models across ROUGE-1, ROUGE-2, ROUGE-L, BERTScore-F1.

    models : dict of model_name -> {metric_name: value}
    """
    # Get all unique metrics
    all_metrics = sorted(set(m for scores in models.values() for m in scores.keys()))
    n_metrics = len(all_metrics)

    if n_metrics < 3:
        logger.warning("Need at least 3 metrics for radar chart, got %d", n_metrics)
        return

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    ax.set_facecolor(CARD_BG)

    for i, (model_name, scores) in enumerate(models.items()):
        values = [scores.get(m, 0) for m in all_metrics]
        values += values[:1]
        color = PALETTE[i % len(PALETTE)]

        ax.plot(angles, values, "-o", linewidth=2, markersize=6, color=color, label=model_name)
        ax.fill(angles, values, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(all_metrics, fontsize=10)
    ax.set_title("🎯 Multi-Metric Model Comparison", fontweight="bold", fontsize=14, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.grid(color=GRID_COLOR, alpha=0.4)

    fig.tight_layout()
    _save(fig, filename, plots_dir)


# ═══════════════════════════════════════════════════════════════════════════
#  6. Bootstrap Confidence Interval Plot
# ═══════════════════════════════════════════════════════════════════════════

def plot_bootstrap_ci(
    comparisons: List[Dict],
    plots_dir: Path,
    filename: str = "week5_bootstrap_ci.png",
):
    """
    Forest plot showing bootstrap confidence intervals for model comparisons.

    comparisons: list of dicts with keys:
      - label: str (e.g., "W4 vs W3")
      - mean_diff: float
      - ci_lower: float
      - ci_upper: float
      - p_value: float
    """
    fig, ax = plt.subplots(figsize=(10, max(4, len(comparisons) * 1.2)))

    y_positions = list(range(len(comparisons)))

    for i, comp in enumerate(comparisons):
        color = ACCENT_GREEN if comp["ci_lower"] > 0 else (ACCENT_RED if comp["ci_upper"] < 0 else ACCENT_ORANGE)
        ax.errorbar(
            comp["mean_diff"],
            i,
            xerr=[[comp["mean_diff"] - comp["ci_lower"]], [comp["ci_upper"] - comp["mean_diff"]]],
            fmt="o", color=color, ecolor=color, elinewidth=2.5, capsize=6, capthick=2, markersize=10,
        )
        sig = "✓" if comp.get("significant_at_005", False) else "✗"
        ax.text(
            comp["ci_upper"] + 0.3, i,
            f'p={comp["p_value"]:.3f} {sig}',
            va="center", fontsize=10, color=TEXT_COLOR,
        )

    ax.axvline(0, color=ACCENT_RED, linestyle="--", linewidth=1.5, alpha=0.7, label="No difference")
    ax.set_yticks(y_positions)
    ax.set_yticklabels([c["label"] for c in comparisons], fontsize=11)
    ax.set_xlabel("ROUGE-2 Difference (points)")
    ax.set_title("📊 Bootstrap Significance Test (95% CI)", fontweight="bold", fontsize=14)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    fig.tight_layout()
    _save(fig, filename, plots_dir)


# ═══════════════════════════════════════════════════════════════════════════
#  7. Summary Dashboard
# ═══════════════════════════════════════════════════════════════════════════

def plot_summary_dashboard(
    best_model_name: str,
    best_scores: Dict[str, float],
    week1_scores: Dict[str, float],
    error_counts: Dict[str, int],
    length_stats: Dict[str, float],
    plots_dir: Path,
    filename: str = "week5_summary_dashboard.png",
):
    """
    Single-figure dashboard summarizing the entire evaluation.
    4 panels: scores overview, improvement over baseline, error breakdown, length stats.
    """
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(
        "🏆 Week 5 — Evaluation Summary Dashboard",
        fontweight="bold", fontsize=18, color=ACCENT_BLUE, y=0.98,
    )

    # Panel 1: Best model scores (top-left)
    ax1 = fig.add_subplot(2, 2, 1)
    metrics = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
    colors_m = [ACCENT_BLUE, ACCENT_GREEN, ACCENT_ORANGE]
    vals = [best_scores.get(m, 0) for m in metrics]
    bars = ax1.barh(metrics, vals, color=colors_m, alpha=0.9, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars, vals):
        ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                 f"{val:.2f}", va="center", fontsize=11, fontweight="bold")
    ax1.set_title(f"🥇 Best: {best_model_name}", fontweight="bold")
    ax1.set_xlim(0, max(vals) * 1.2)

    # Panel 2: Improvement over W1 (top-right)
    ax2 = fig.add_subplot(2, 2, 2)
    improvements = [best_scores.get(m, 0) - week1_scores.get(m, 0) for m in metrics]
    bars2 = ax2.barh(metrics, improvements, color=[ACCENT_CYAN]*3, alpha=0.9, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars2, improvements):
        ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                 f"+{val:.2f}", va="center", fontsize=11, fontweight="bold", color=ACCENT_GREEN)
    ax2.set_title("📈 Improvement over W1 Lead-3", fontweight="bold")
    ax2.set_xlim(0, max(improvements) * 1.3)

    # Panel 3: Error breakdown (bottom-left)
    ax3 = fig.add_subplot(2, 2, 3)
    labels = list(error_counts.keys())
    values = list(error_counts.values())
    colors_e = {
        "good": ACCENT_GREEN, "hallucination": ACCENT_RED,
        "truncation": ACCENT_ORANGE, "repetition": ACCENT_PURPLE,
    }
    c = [colors_e.get(l, ACCENT_CYAN) for l in labels]
    ax3.barh(labels, values, color=c, alpha=0.9, edgecolor="white", linewidth=0.5)
    for i, (lbl, val) in enumerate(zip(labels, values)):
        ax3.text(val + 0.5, i, str(val), va="center", fontsize=11, fontweight="bold")
    ax3.set_title("🔍 Error Analysis", fontweight="bold")

    # Panel 4: Length stats (bottom-right)
    ax4 = fig.add_subplot(2, 2, 4)
    stat_labels = ["Avg Pred Len", "Avg Ref Len", "Compression\nRatio", "Length\nRatio"]
    stat_values = [
        length_stats.get("avg_pred_len_words", 0),
        length_stats.get("avg_ref_len_words", 0),
        length_stats.get("avg_compression_ratio", 0),
        length_stats.get("avg_length_ratio", 0),
    ]
    bars4 = ax4.barh(stat_labels, stat_values, color=[ACCENT_PURPLE]*4, alpha=0.9, edgecolor="white", linewidth=0.5)
    for bar, val in zip(bars4, stat_values):
        ax4.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                 f"{val:.1f}", va="center", fontsize=11, fontweight="bold")
    ax4.set_title("📏 Length Statistics", fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, filename, plots_dir)
