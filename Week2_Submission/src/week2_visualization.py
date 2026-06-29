"""
week2_visualization.py
======================
Plotting utilities for Week 2 experiments.

All plots are saved at >= 150 DPI with tight_layout and clear labels.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for CI / script runs
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

# Defaults
PLOT_DPI = 150
LABEL_NAMES = ["Not Selected", "Selected"]
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)


# ------------------------------------------------------------------
# 1.  Confusion matrix
# ------------------------------------------------------------------

def plot_confusion_matrix(
    cm,
    title: str = "Confusion Matrix",
    labels=None,
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Plot and optionally save a confusion matrix heatmap.

    Parameters
    ----------
    cm : ndarray
        Confusion matrix from sklearn.
    title : str
        Plot title.
    labels : list of str, optional
        Class label names (default: Not Selected / Selected).
    save_path : str, optional
        If given, save the figure to this path.
    dpi : int
        Dots per inch.
    """
    labels = labels or LABEL_NAMES
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax,
        linewidths=0.5, linecolor="gray",
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 2.  TF-IDF feature importance  (top N)
# ------------------------------------------------------------------

def plot_feature_importance(
    feature_names,
    coefficients,
    top_n: int = 20,
    title: str = "Top TF-IDF Features",
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Horizontal bar chart of the top-N TF-IDF feature coefficients.

    Parameters
    ----------
    feature_names : array-like of str
    coefficients : array-like of float
        Model coefficients (e.g. Logistic Regression .coef_[0]).
    top_n : int
    """
    idx = np.argsort(np.abs(coefficients))[-top_n:]
    fig, ax = plt.subplots(figsize=(8, max(6, top_n * 0.3)))

    colors = ["#d9534f" if c < 0 else "#5cb85c" for c in coefficients[idx]]
    ax.barh(
        range(len(idx)),
        coefficients[idx],
        color=colors,
        edgecolor="gray",
        linewidth=0.4,
    )
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([feature_names[i] for i in idx], fontsize=10)
    ax.set_xlabel("Coefficient Value", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 3.  Model comparison bar chart (grouped)
# ------------------------------------------------------------------

def plot_model_comparison(
    results_df: pd.DataFrame,
    metric_cols: list = None,
    title: str = "Model Comparison — Classification Metrics",
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Grouped bar chart comparing multiple models across metrics.

    Parameters
    ----------
    results_df : pd.DataFrame
        Must contain a 'Model' column and numeric metric columns.
    metric_cols : list of str, optional
        Columns to plot. Defaults to common ones.
    """
    if metric_cols is None:
        metric_cols = [c for c in results_df.columns
                       if c not in ("Model", "Approach", "Train_Time_s")]
    
    df_plot = results_df.set_index("Model")[metric_cols]
    
    fig, ax = plt.subplots(figsize=(max(10, len(df_plot) * 1.5), 6))
    df_plot.plot(kind="bar", ax=ax, width=0.75, edgecolor="gray", linewidth=0.5)
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", fontsize=10)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 4.  Embedding comparison scatter / bar
# ------------------------------------------------------------------

def plot_embedding_comparison(
    results_df: pd.DataFrame,
    metric: str = "F1_Macro",
    title: str = "Embedding Method Comparison — F1 Macro",
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Bar chart comparing F1 (or other metric) across embedding methods.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = sns.color_palette("viridis", len(results_df))
    bars = ax.bar(
        results_df["Model"],
        results_df[metric],
        color=colors,
        edgecolor="gray",
        linewidth=0.5,
    )
    for bar, val in zip(bars, results_df[metric]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold",
        )
    ax.set_ylabel(metric.replace("_", " "), fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xticklabels(
        results_df["Model"], rotation=25, ha="right", fontsize=10,
    )
    ax.set_ylim(0, min(1.05, results_df[metric].max() + 0.1))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 5.  Training time comparison
# ------------------------------------------------------------------

def plot_training_time(
    results_df: pd.DataFrame,
    title: str = "Training Time Comparison",
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Horizontal bar chart of training time per model.
    """
    fig, ax = plt.subplots(figsize=(8, max(4, len(results_df) * 0.6)))
    colors = sns.color_palette("coolwarm", len(results_df))
    ax.barh(
        results_df["Model"],
        results_df["Train_Time_s"],
        color=colors,
        edgecolor="gray",
        linewidth=0.5,
    )
    for i, (val, name) in enumerate(
        zip(results_df["Train_Time_s"], results_df["Model"])
    ):
        ax.text(val + 0.05, i, f"{val:.2f}s", va="center", fontsize=9)
    ax.set_xlabel("Time (seconds)", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 6.  Error analysis — distribution by dialogue length bucket
# ------------------------------------------------------------------

def plot_error_analysis(
    error_df: pd.DataFrame,
    title: str = "Error Distribution by Dialogue Length",
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """
    Bar chart showing misclassification rates by dialogue-length buckets.

    Parameters
    ----------
    error_df : pd.DataFrame
        Must contain columns: dialogue_length, is_error (bool/int).
    """
    if error_df.empty:
        return None

    df = error_df.copy()
    bins = [0, 50, 100, 200, 500, float("inf")]
    bin_labels = ["0–50", "51–100", "101–200", "201–500", "500+"]
    df["length_bucket"] = pd.cut(
        df["dialogue_length"], bins=bins, labels=bin_labels, right=True,
    )

    bucket_stats = (
        df.groupby("length_bucket", observed=False)
        .agg(total=("is_error", "count"), errors=("is_error", "sum"))
    )
    bucket_stats["error_rate"] = bucket_stats["errors"] / bucket_stats["total"].replace(0, 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = sns.color_palette("Reds_d", len(bucket_stats))
    bars = ax.bar(
        bucket_stats.index.astype(str),
        bucket_stats["error_rate"],
        color=colors,
        edgecolor="gray",
        linewidth=0.5,
    )
    for bar, val, cnt in zip(
        bars, bucket_stats["error_rate"], bucket_stats["total"]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.2%}\n(n={cnt})",
            ha="center", va="bottom", fontsize=9,
        )
    ax.set_xlabel("Dialogue Length (words)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Error Rate", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_ylim(0, min(1.0, bucket_stats["error_rate"].max() + 0.15))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


# ------------------------------------------------------------------
# 7.  Side-by-side confusion matrices
# ------------------------------------------------------------------

def plot_side_by_side_cm(
    cm1, cm2,
    title1: str = "TF-IDF Best",
    title2: str = "Embedding Best",
    labels=None,
    save_path: str = None,
    dpi: int = PLOT_DPI,
):
    """Plot two confusion matrices side by side."""
    labels = labels or LABEL_NAMES
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, cm, title in zip(axes, [cm1, cm2], [title1, title2]):
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels, ax=ax,
            linewidths=0.5, linecolor="gray",
        )
        ax.set_xlabel("Predicted", fontweight="bold")
        ax.set_ylabel("True", fontweight="bold")
        ax.set_title(title, fontsize=13, fontweight="bold")
    plt.suptitle(
        "Best TF-IDF vs Best Embedding — Confusion Matrices",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fig


if __name__ == "__main__":
    cm = np.array([[80, 20], [10, 90]])
    plot_confusion_matrix(cm, title="Test CM")
    print("✅ week2_visualization.py completed successfully")
