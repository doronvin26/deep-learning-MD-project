"""
Generate presentation-ready PNG charts from 20-fold LOVO results saved under
`models/training data/`.

Produces 5 figures in `models/training data/plots/`:
  1. 1_learning_curves.png     - Train/Val Loss, Val Acc & Val Macro-F1 across epochs
  2. 2_model_comparison.png    - Accuracy, Macro-F1 & per-class Recall vs KNN baseline
  3. 3_confusion_matrices.png  - 3x3 Confusion Matrix heatmaps (counts + %)
  4. 4_per_video_accuracy.png  - Per-video LOVO accuracy comparison
  5. 5_pr_roc_curves.png       - One-vs-Rest Precision-Recall & ROC curves
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

CLASSES = ["High", "Medium", "Low"]
KNN_BASELINE = {
    "lovo_accuracy": 0.7487,
    "macro_f1": 0.7201,
    "high_recall": 0.9149,
    "medium_recall": 0.7496,
    "low_recall": 0.4859,
}


def plot_learning_curves(results_dir: str, models: list[str], plots_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = sns.color_palette("Set2", len(models))

    for idx, name in enumerate(models):
        df = pd.read_csv(os.path.join(results_dir, name, "epoch_history.csv"))
        g = df.groupby("epoch")
        ep = g["train_loss"].mean().index.to_numpy()
        c = colors[idx]

        # 1. Train & Val Loss
        axes[0].plot(ep, g["train_loss"].mean(), linestyle="--", color=c, alpha=0.65, label=f"{name} (train)")
        val_m, val_s = g["val_loss"].mean(), g["val_loss"].std().fillna(0)
        axes[0].plot(ep, val_m, color=c, linewidth=2, label=f"{name} (val)")
        axes[0].fill_between(ep, val_m - val_s, val_m + val_s, color=c, alpha=0.12)

        # 2. Val Accuracy
        acc_m, acc_s = g["val_acc"].mean(), g["val_acc"].std().fillna(0)
        axes[1].plot(ep, acc_m, color=c, linewidth=2, label=name)
        axes[1].fill_between(ep, acc_m - acc_s, acc_m + acc_s, color=c, alpha=0.12)

        # 3. Val Macro-F1
        f1_m, f1_s = g["val_macro_f1"].mean(), g["val_macro_f1"].std().fillna(0)
        axes[2].plot(ep, f1_m, color=c, linewidth=2, label=name)
        axes[2].fill_between(ep, f1_m - f1_s, f1_m + f1_s, color=c, alpha=0.12)

    axes[0].set_title("Train vs. Val Loss (Mean ± Std)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Accuracy (Mean ± Std)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(fontsize=9)

    axes[2].set_title("Validation Macro-F1 (Mean ± Std)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend(fontsize=9)

    for ax in axes:
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "1_learning_curves.png"), dpi=200)
    plt.close()


def plot_model_comparison(summary_df: pd.DataFrame, plots_dir: str) -> None:
    metrics = [
        ("lovo_accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("high_recall", "High Recall"),
        ("medium_recall", "Medium Recall"),
        ("low_recall", "Low Recall"),
    ]
    x = np.arange(len(metrics))
    models = summary_df["model"].tolist()
    width = 0.72 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    colors = sns.color_palette("Set2", len(models))

    for i, (_, row) in enumerate(summary_df.iterrows()):
        vals = [row[m[0]] for m in metrics]
        offset = (i - (len(models) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=row["model"], color=colors[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    # KNN LOVO baseline markers
    knn_vals = [KNN_BASELINE[m[0]] for m in metrics]
    ax.scatter(x, knn_vals, color="crimson", marker="D", s=65, zorder=5, label="KNN Baseline (LOVO)")
    for xi, kv in zip(x, knn_vals):
        ax.hlines(kv, xi - 0.36, xi + 0.36, colors="crimson", linestyles="--", linewidth=1.4, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics], fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("20-Fold LOVO Model Comparison vs. Classical KNN Baseline", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "2_model_comparison.png"), dpi=200)
    plt.close()


def plot_confusion_matrices(results_dir: str, models: list[str], plots_dir: str) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.6))
    if len(models) == 1:
        axes = [axes]

    for ax, name in zip(axes, models):
        cm_df = pd.read_csv(os.path.join(results_dir, name, "confusion_matrix.csv"), index_col=0)
        cm = cm_df.to_numpy()
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        annot = np.array([[f"{cm[r, c]}\n({cm_pct[r, c]:.1f}%)" for c in range(3)] for r in range(3)])

        sns.heatmap(
            cm_pct,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0,
            vmax=100,
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            cbar=False,
            ax=ax,
        )
        ax.set_title(f"{name} (LOVO)", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "3_confusion_matrices.png"), dpi=200)
    plt.close()


def plot_per_video_accuracy(results_dir: str, models: list[str], plots_dir: str) -> None:
    merged = None
    for name in models:
        df = pd.read_csv(os.path.join(results_dir, name, "fold_results.csv"))[["val_video", "val_acc"]]
        df = df.rename(columns={"val_acc": name})
        merged = df if merged is None else merged.merge(df, on="val_video")

    merged = merged.sort_values(by=models[0])
    y = np.arange(len(merged))
    h = 0.78 / max(len(models), 1)
    colors = sns.color_palette("Set2", len(models))

    fig, ax = plt.subplots(figsize=(11, 7.5))
    for i, name in enumerate(models):
        offset = (i - (len(models) - 1) / 2) * h
        ax.barh(y + offset, merged[name], h, label=name, color=colors[i])

    ax.set_yticks(y)
    ax.set_yticklabels(merged["val_video"], fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Validation Accuracy")
    ax.set_title("Per-Video LOVO Accuracy Across All 20 Recording Sessions", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "4_per_video_accuracy.png"), dpi=200)
    plt.close()


def plot_pr_roc_curves(results_dir: str, winner_name: str, plots_dir: str) -> None:
    df = pd.read_csv(os.path.join(results_dir, winner_name, "oof_predictions.csv"))
    y_true = label_binarize(df["y_true"], classes=CLASSES)
    y_score = df[[f"prob_{c}" for c in CLASSES]].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#2b8cbe", "#fdae61", "#d7191c"]

    for i, cls in enumerate(CLASSES):
        # Precision-Recall
        p, r, _ = precision_recall_curve(y_true[:, i], y_score[:, i])
        ap = average_precision_score(y_true[:, i], y_score[:, i])
        ax1.plot(r, p, color=colors[i], linewidth=2, label=f"{cls} (AP={ap:.3f})")

        # ROC
        fpr, tpr, _ = roc_curve(y_true[:, i], y_score[:, i])
        roc_auc = auc(fpr, tpr)
        ax2.plot(fpr, tpr, color=colors[i], linewidth=2, label=f"{cls} (AUC={roc_auc:.3f})")

    ax1.set_title(f"Precision-Recall Curves — {winner_name} (LOVO)")
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax2.set_title(f"ROC Curves — {winner_name} (LOVO)")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "5_pr_roc_curves.png"), dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot LOVO validation graphs.")
    parser.add_argument(
        "--results-dir",
        default=os.path.join("models", "training data"),
        help="Directory containing train_lovo.py outputs.",
    )
    parser.add_argument(
        "--plots-dir",
        default=os.path.join("models", "plots"),
        help="Directory to save generated PNG charts.",
    )
    args = parser.parse_args()

    plots_dir = args.plots_dir
    os.makedirs(plots_dir, exist_ok=True)

    summary_df = pd.read_csv(os.path.join(args.results_dir, "comparison_summary.csv"))
    with open(os.path.join(args.results_dir, "comparison_summary.json"), "r", encoding="utf-8") as f:
        report = json.load(f)

    models = summary_df["model"].tolist()
    winner = report["recommended_winner"]

    plot_learning_curves(args.results_dir, models, plots_dir)
    plot_model_comparison(summary_df, plots_dir)
    plot_confusion_matrices(args.results_dir, models, plots_dir)
    plot_per_video_accuracy(args.results_dir, models, plots_dir)
    plot_pr_roc_curves(args.results_dir, winner, plots_dir)

    print(f"Saved all 5 presentation plots to '{plots_dir}'.")


if __name__ == "__main__":
    main()
