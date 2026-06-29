"""
week4_visualization.py
======================
Plots for Week 4 data augmentation ablation study.

Generates:
  - Ablation bar chart (ROUGE-1/2/L across all experiments)
  - Training curve comparison (with vs without augmentation)
  - Augmentation size vs ROUGE scatter
  - Qualitative side-by-side examples
"""

import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

# ── Style ──────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f1117",
    "axes.facecolor": "#1a1d27",
    "axes.edgecolor": "#3a3d52",
    "axes.labelcolor": "#e0e0e0",
    "xtick.color": "#a0a0b0",
    "ytick.color": "#a0a0b0",
    "text.color": "#e0e0e0",
    "grid.color": "#2a2d3a",
    "grid.alpha": 0.5,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "legend.framealpha": 0.3,
})

PALETTE = ["#6c8ebf", "#82b366", "#d79b00", "#ae4132", "#7b68ee", "#20b2aa"]

# Default plots directory — can be overridden when calling functions
_DEFAULT_PLOTS_DIR = Path(__file__).resolve().parent.parent / "results" / "plots"


def _savefig(fig: plt.Figure, path: Path, tight: bool = True) -> None:
    """Save figure to disk and close it."""
    os.makedirs(path.parent, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(str(path), dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Saved plot: %s", path)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Ablation Bar Chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_ablation_bar(
    ablation_df: pd.DataFrame,
    plots_dir: Optional[Path] = None,
    filename: str = "week4_ablation_bar.png",
) -> None:
    """
    Grouped bar chart showing ROUGE-1 / ROUGE-2 / ROUGE-L
    for every row in the ablation table.

    Parameters
    ----------
    ablation_df : pd.DataFrame
        Must have columns: ['Model', 'ROUGE-1', 'ROUGE-2', 'ROUGE-L'].
    """
    plots_dir = plots_dir or _DEFAULT_PLOTS_DIR
    models = ablation_df["Model"].tolist()
    r1 = ablation_df["ROUGE-1"].tolist()
    r2 = ablation_df["ROUGE-2"].tolist()
    rl = ablation_df["ROUGE-L"].tolist()

    n = len(models)
    x = np.arange(n)
    width = 0.26

    fig, ax = plt.subplots(figsize=(max(10, n * 2), 5), facecolor="#0f1117")
    ax.set_facecolor("#1a1d27")

    bars1 = ax.bar(x - width, r1, width, label="ROUGE-1", color=PALETTE[0], alpha=0.9)
    bars2 = ax.bar(x,         r2, width, label="ROUGE-2", color=PALETTE[1], alpha=0.9)
    bars3 = ax.bar(x + width, rl, width, label="ROUGE-L", color=PALETTE[2], alpha=0.9)

    # Value labels on top of bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.3,
                f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.5, color="#e0e0e0",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("ROUGE Score")
    ax.set_title("Week 4 Ablation Study — Data Augmentation vs. Baselines")
    ax.legend()
    ax.grid(axis="y", linewidth=0.5)
    ax.set_ylim(0, max(r1 + r2 + rl) * 1.15)

    # Highlight the best model row
    if len(models) > 1:
        best_idx = ablation_df["ROUGE-2"].astype(float).idxmax()
        ax.axvspan(best_idx - 0.5, best_idx + 0.5, color="#82b366", alpha=0.08, zorder=0)

    _savefig(fig, plots_dir / filename)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Aug Ratio vs. ROUGE Line Plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_aug_ratio_vs_rouge(
    ratios: List[float],
    rouge_scores: List[Dict[str, float]],
    plots_dir: Optional[Path] = None,
    filename: str = "week4_aug_ratio_vs_rouge.png",
) -> None:
    """
    Line plot showing ROUGE-2 and ROUGE-L vs augmentation ratio.

    Parameters
    ----------
    ratios : List[float]
        e.g. [0.0, 0.10, 0.30, 0.50]
    rouge_scores : List[dict]
        Each dict has keys 'ROUGE-1', 'ROUGE-2', 'ROUGE-L'.
    """
    plots_dir = plots_dir or _DEFAULT_PLOTS_DIR
    r1 = [s["ROUGE-1"] for s in rouge_scores]
    r2 = [s["ROUGE-2"] for s in rouge_scores]
    rl = [s["ROUGE-L"] for s in rouge_scores]
    x = [r * 100 for r in ratios]

    fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#0f1117")
    ax.set_facecolor("#1a1d27")

    ax.plot(x, r1, "o-", color=PALETTE[0], label="ROUGE-1", linewidth=2, markersize=7)
    ax.plot(x, r2, "s-", color=PALETTE[1], label="ROUGE-2", linewidth=2, markersize=7)
    ax.plot(x, rl, "^-", color=PALETTE[2], label="ROUGE-L", linewidth=2, markersize=7)

    # Annotate each point
    for xi, (y1, y2, y3) in zip(x, zip(r1, r2, rl)):
        for y, c in zip([y1, y2, y3], PALETTE[:3]):
            ax.annotate(
                f"{y:.1f}", (xi, y),
                textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8, color=c,
            )

    ax.set_xlabel("Augmentation Ratio (%)")
    ax.set_ylabel("ROUGE Score")
    ax.set_title("Effect of Augmentation Ratio on ROUGE Scores")
    ax.legend()
    ax.grid(linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r)}%" for r in x])

    _savefig(fig, plots_dir / filename)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Method Comparison Bar Chart
# ─────────────────────────────────────────────────────────────────────────────

def plot_method_comparison(
    method_results: Dict[str, Dict[str, float]],
    plots_dir: Optional[Path] = None,
    filename: str = "week4_method_comparison.png",
) -> None:
    """
    Bar chart comparing augmentation methods.

    Parameters
    ----------
    method_results : dict
        e.g. {
            'No Augmentation': {'ROUGE-1': 38.65, 'ROUGE-2': 15.70, 'ROUGE-L': 31.74},
            'Back-Translation 30%': {...},
            'Synonym Replacement 30%': {...},
        }
    """
    plots_dir = plots_dir or _DEFAULT_PLOTS_DIR
    methods = list(method_results.keys())
    r1_vals = [method_results[m]["ROUGE-1"] for m in methods]
    r2_vals = [method_results[m]["ROUGE-2"] for m in methods]
    rl_vals = [method_results[m]["ROUGE-L"] for m in methods]

    n = len(methods)
    x = np.arange(n)
    width = 0.26

    fig, ax = plt.subplots(figsize=(max(8, n * 2.5), 5), facecolor="#0f1117")
    ax.set_facecolor("#1a1d27")

    ax.bar(x - width, r1_vals, width, label="ROUGE-1", color=PALETTE[0], alpha=0.9)
    ax.bar(x,         r2_vals, width, label="ROUGE-2", color=PALETTE[1], alpha=0.9)
    ax.bar(x + width, rl_vals, width, label="ROUGE-L", color=PALETTE[2], alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("ROUGE Score")
    ax.set_title("Augmentation Method Comparison (30% ratio)")
    ax.legend()
    ax.grid(axis="y", linewidth=0.5)

    _savefig(fig, plots_dir / filename)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Training Curve Comparison
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves_comparison(
    history_baseline: List[Dict],
    history_aug: List[Dict],
    aug_label: str = "Back-Translation 30%",
    plots_dir: Optional[Path] = None,
    filename: str = "week4_training_curves.png",
) -> None:
    """
    Side-by-side training loss and eval ROUGE-2 curves for baseline vs augmented.

    Parameters
    ----------
    history_baseline / history_aug : List[dict]
        Each dict has at least 'step', 'loss', and optionally 'eval_rouge2'.
    """
    plots_dir = plots_dir or _DEFAULT_PLOTS_DIR

    def _extract(history, key):
        return [e[key] for e in history if key in e]

    def _steps(history, key):
        return [e["step"] for e in history if key in e]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="#0f1117")

    for ax, hist, label, color in zip(
        axes,
        [history_baseline, history_aug],
        ["No Augmentation", aug_label],
        [PALETTE[0], PALETTE[1]],
    ):
        ax.set_facecolor("#1a1d27")
        steps = _steps(hist, "loss")
        losses = _extract(hist, "loss")
        if steps and losses:
            ax.plot(steps, losses, "-", color=color, linewidth=2, label="Train Loss")

        eval_steps = _steps(hist, "eval_rouge2")
        eval_r2 = _extract(hist, "eval_rouge2")
        if eval_steps and eval_r2:
            ax2 = ax.twinx()
            ax2.plot(eval_steps, eval_r2, "--", color="#d79b00", linewidth=2, label="Eval ROUGE-2")
            ax2.set_ylabel("Eval ROUGE-2", color="#d79b00")
            ax2.tick_params(axis="y", colors="#d79b00")
            ax2.set_facecolor("#1a1d27")

        ax.set_xlabel("Step")
        ax.set_ylabel("Training Loss")
        ax.set_title(label)
        ax.grid(linewidth=0.5)

    fig.suptitle("Training Curve Comparison: Augmentation vs. Baseline", y=1.02)
    _savefig(fig, plots_dir / filename)


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Qualitative Examples
# ─────────────────────────────────────────────────────────────────────────────

def plot_qualitative_examples(
    examples: List[Dict],
    plots_dir: Optional[Path] = None,
    filename: str = "week4_qualitative_examples.png",
) -> None:
    """
    Plot qualitative examples showing dialogue / gold / baseline / augmented predictions.

    Parameters
    ----------
    examples : List[dict]
        Each dict: {
            'dialogue': str,
            'gold': str,
            'baseline_pred': str,
            'aug_pred': str,
            'label': str (e.g. '✅ IMPROVEMENT' or '❌ SAME')
        }
    """
    plots_dir = plots_dir or _DEFAULT_PLOTS_DIR
    n = len(examples)
    fig, axes = plt.subplots(n, 1, figsize=(12, n * 3.5), facecolor="#0f1117")
    if n == 1:
        axes = [axes]

    for ax, ex in zip(axes, examples):
        ax.set_facecolor("#1a1d27")
        ax.axis("off")

        label_color = "#82b366" if "✅" in ex.get("label", "") else "#ae4132"
        title = f"{ex.get('label', '')}  |  {ex.get('dialogue', '')[:80]}..."
        ax.set_title(title, fontsize=9, color=label_color, loc="left", pad=4)

        text_content = (
            f"GOLD:      {ex.get('gold', '')}\n"
            f"BASELINE:  {ex.get('baseline_pred', '')}\n"
            f"AUGMENTED: {ex.get('aug_pred', '')}"
        )
        ax.text(
            0.01, 0.5, text_content,
            transform=ax.transAxes,
            fontsize=9, verticalalignment="center",
            fontfamily="monospace", color="#e0e0e0",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#0f1117", alpha=0.6),
        )

    fig.suptitle("Qualitative Examples — Baseline vs. Augmented Model", fontsize=12, y=1.01)
    _savefig(fig, plots_dir / filename)


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Cross-Week ROUGE Progression
# ─────────────────────────────────────────────────────────────────────────────

def plot_cross_week_progression(
    rows: List[Dict],
    plots_dir: Optional[Path] = None,
    filename: str = "week4_cross_week_rouge.png",
) -> None:
    """
    Line + scatter plot showing ROUGE-2 progression from W1 → W4.

    Parameters
    ----------
    rows : List[dict]
        Each dict: {'label': str, 'ROUGE-2': float}
    """
    plots_dir = plots_dir or _DEFAULT_PLOTS_DIR
    labels = [r["label"] for r in rows]
    r2_vals = [r["ROUGE-2"] for r in rows]
    x = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(10, 4.5), facecolor="#0f1117")
    ax.set_facecolor("#1a1d27")

    ax.plot(x, r2_vals, "o-", color=PALETTE[1], linewidth=2.5, markersize=9, zorder=5)
    for xi, (yi, label) in enumerate(zip(r2_vals, labels)):
        ax.annotate(
            f"{yi:.2f}", (xi, yi),
            textcoords="offset points", xytext=(0, 10),
            ha="center", fontsize=9, color="#82b366",
        )

    # Shade area under curve
    ax.fill_between(x, r2_vals, alpha=0.1, color=PALETTE[1])

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("ROUGE-2 Score")
    ax.set_title("ROUGE-2 Progression — Week 1 → Week 4")
    ax.grid(linewidth=0.5)

    _savefig(fig, plots_dir / filename)
