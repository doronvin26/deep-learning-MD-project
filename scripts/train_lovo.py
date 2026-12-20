"""
20-Fold Leave-One-Video-Out (LOVO) training & validation loop for candidate MLPs.

Trains `small_mlp`, `medium_mlp`, and `deep_mlp` with CrossEntropyLoss, AdamW,
CosineAnnealingLR, and early stopping, saving all training curves, fold metrics,
confusion matrices, and a side-by-side comparison under `models/training data/`.

Never touches `data/test set/`.
"""

import argparse
import copy
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import StandardScaler

# Allow importing models/model.py from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from models.model import SimpleMLP

CLASSES = ["High", "Medium", "Low"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

ENGINEERED_FEATURES = [
    "left_body_angle",
    "right_body_angle",
    "left_angle_elbow",
    "right_angle_elbow",
    "right_wrist_shoulder_hip",
    "left_wrist_shoulder_hip",
    "left_arm_distance",
    "right_arm_distance",
    "left_arm_index_shoulder",
    "right_arm_index_shoulder",
    "left_torso_px",
    "right_torso_px",
    "avg_torso_px",
    "left_arm_ratio",
    "right_arm_ratio",
    "left_shoulder_elbow_y_norm",
    "right_shoulder_elbow_y_norm",
    "left_hip_deviation_norm",
    "right_hip_deviation_norm",
    "left_knee_angle",
    "right_knee_angle",
    "body_alignment_angle",
    "hip_line_error",
    "left_arm_compression",
    "right_arm_compression",
    "avg_arm_compression",
    "elbow_symmetry",
    "avg_elbow_angle",
    "avg_body_angle",
    "delta_left_elbow_angle",
    "delta_right_elbow_angle",
    "avg_delta_elbow_angle",
    "delta_hip_line_error",
    "delta_body_alignment_angle",
]

CANDIDATE_CONFIGS = {
    "small_mlp": {"hidden_dims": (64, 32), "dropouts": (0.20, 0.20)},
    "medium_mlp": {"hidden_dims": (128, 64), "dropouts": (0.25, 0.25)},
    "deep_mlp": {"hidden_dims": (256, 128, 64), "dropouts": (0.35, 0.30, 0.25)},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_csv_folder(folder: str, is_original: bool = False) -> pd.DataFrame:
    paths = sorted(glob.glob(os.path.join(folder, "*.csv")))
    if not paths:
        return pd.DataFrame()

    cols_needed = ENGINEERED_FEATURES + ["is_valid_frame", "pushup_phase"]
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        df = df[df["is_valid_frame"] == True].copy()
        df = df[df["pushup_phase"].isin(CLASSES)].copy()
        if is_original or "source_video" not in df.columns:
            df["source_video"] = os.path.basename(p)
        dfs.append(df[cols_needed + ["source_video"]])

    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def load_datasets(data_dir: str, data_mode: str = "all"):
    """Load original training videos (used for LOVO val) and full training pool."""
    orig_df = load_csv_folder(data_dir, is_original=True)
    if orig_df.empty:
        raise FileNotFoundError(f"No valid training CSVs found in '{data_dir}'.")

    pool_parts = [orig_df]
    aug_root = os.path.join(data_dir, "augmented")
    if data_mode in ("mirrored", "noisy", "all"):
        pool_parts.append(load_csv_folder(os.path.join(aug_root, "mirrored")))
    if data_mode in ("noisy", "all"):
        pool_parts.append(load_csv_folder(os.path.join(aug_root, "noisy")))
    if data_mode == "all":
        pool_parts.append(load_csv_folder(os.path.join(aug_root, "balanced_noisy")))

    train_pool_df = pd.concat([p for p in pool_parts if not p.empty], ignore_index=True)
    return orig_df, train_pool_df


def train_one_fold(
    model_cfg: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    args,
    device: torch.device,
):
    scaler = StandardScaler()
    X_tr = np.ascontiguousarray(scaler.fit_transform(X_train), dtype=np.float32)
    X_va = np.ascontiguousarray(scaler.transform(X_val), dtype=np.float32)
    y_tr_arr = np.ascontiguousarray(y_train, dtype=np.int64)
    y_va_arr = np.ascontiguousarray(y_val, dtype=np.int64)

    X_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr_arr).to(device)
    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va_arr).to(device)
    n_train = len(y_tr_t)
    bs = args.batch_size

    model = SimpleMLP(
        in_features=len(ENGINEERED_FEATURES),
        num_classes=len(CLASSES),
        hidden_dims=model_cfg["hidden_dims"],
        dropouts=model_cfg["dropouts"],
        feature_dropout=args.feature_dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        # --- Train ---
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        perm = torch.randperm(n_train, device=device)
        limit = (n_train // bs) * bs if n_train > bs else n_train
        for start in range(0, limit, bs):
            idx = perm[start : start + bs]
            xb, yb = X_tr_t[idx], y_tr_t[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            tr_loss_sum += loss.item() * len(yb)
            tr_correct += (logits.argmax(dim=1) == yb).sum().item()
            tr_total += len(yb)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        train_loss = tr_loss_sum / tr_total
        train_acc = tr_correct / tr_total

        # --- Validate ---
        model.eval()
        with torch.no_grad():
            val_logits = model(X_va_t)
            val_loss = criterion(val_logits, y_va_t).item()
            val_preds = val_logits.argmax(dim=1)
            val_acc = (val_preds == y_va_t).float().mean().item()
            val_macro_f1 = float(
                f1_score(y_val, val_preds.cpu().numpy(), average="macro", zero_division=0)
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "lr": current_lr,
        })

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                break

    # Restore best-val-loss weights and compute final fold predictions
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_logits = model(X_va_t)
        val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()
        val_preds = val_logits.argmax(dim=1).cpu().numpy()

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return history, best_epoch, best_val_loss, val_preds, val_probs, num_params


def evaluate_model_lovo(
    model_name: str,
    model_cfg: dict,
    orig_df: pd.DataFrame,
    train_pool_df: pd.DataFrame,
    out_root: str,
    args,
    device: torch.device,
) -> dict:
    print(f"\n{'=' * 60}\nRunning 20-fold LOVO for: {model_name}\n{'=' * 60}")
    t0 = time.time()
    videos = sorted(orig_df["source_video"].unique())

    all_epochs = []
    fold_rows = []
    oof_rows = []
    y_true_all, y_pred_all = [], []
    num_params = 0

    for fold_idx, val_video in enumerate(videos, start=1):
        set_seed(args.seed + fold_idx)

        val_df = orig_df[orig_df["source_video"] == val_video]
        tr_df = train_pool_df[train_pool_df["source_video"] != val_video]

        X_tr = tr_df[ENGINEERED_FEATURES].to_numpy(dtype=np.float32)
        y_tr = tr_df["pushup_phase"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)
        X_va = val_df[ENGINEERED_FEATURES].to_numpy(dtype=np.float32)
        y_va = val_df["pushup_phase"].map(CLASS_TO_IDX).to_numpy(dtype=np.int64)

        history, best_ep, best_vloss, preds, probs, num_params = train_one_fold(
            model_cfg, X_tr, y_tr, X_va, y_va, args, device
        )

        for row in history:
            row["fold"] = fold_idx
            row["val_video"] = val_video
            all_epochs.append(row)

        fold_acc = accuracy_score(y_va, preds)
        fold_f1 = float(f1_score(y_va, preds, average="macro", zero_division=0))
        fold_rows.append({
            "fold": fold_idx,
            "val_video": val_video,
            "train_samples": len(y_tr),
            "val_samples": len(y_va),
            "best_epoch": best_ep,
            "best_val_loss": best_vloss,
            "val_acc": fold_acc,
            "val_macro_f1": fold_f1,
            "final_train_loss": history[best_ep - 1]["train_loss"],
        })

        for yt, yp, pr in zip(y_va, preds, probs):
            oof_rows.append({
                "val_video": val_video,
                "y_true": CLASSES[yt],
                "y_pred": CLASSES[yp],
                "prob_High": float(pr[0]),
                "prob_Medium": float(pr[1]),
                "prob_Low": float(pr[2]),
            })

        y_true_all.extend(y_va.tolist())
        y_pred_all.extend(preds.tolist())
        print(
            f"  Fold {fold_idx:02d}/{len(videos)} [{val_video:<32}] "
            f"best_ep={best_ep:02d} | val_loss={best_vloss:.4f} | val_acc={fold_acc:.4f}"
        )

    elapsed_sec = time.time() - t0
    y_true_arr = np.array(y_true_all)
    y_pred_arr = np.array(y_pred_all)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1, 2])

    # Save per-model outputs
    model_dir = os.path.join(out_root, model_name)
    os.makedirs(model_dir, exist_ok=True)
    pd.DataFrame(all_epochs).to_csv(os.path.join(model_dir, "epoch_history.csv"), index=False)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(os.path.join(model_dir, "fold_results.csv"), index=False)
    pd.DataFrame(oof_rows).to_csv(os.path.join(model_dir, "oof_predictions.csv"), index=False)
    pd.DataFrame(
        cm,
        index=[f"Actual_{c}" for c in CLASSES],
        columns=[f"Pred_{c}" for c in CLASSES],
    ).to_csv(os.path.join(model_dir, "confusion_matrix.csv"))

    summary = {
        "model": model_name,
        "hidden_dims": list(model_cfg["hidden_dims"]),
        "dropouts": list(model_cfg["dropouts"]),
        "params": num_params,
        "mean_best_val_loss": float(fold_df["best_val_loss"].mean()),
        "mean_best_train_loss": float(fold_df["final_train_loss"].mean()),
        "avg_best_epoch": float(fold_df["best_epoch"].mean()),
        "lovo_accuracy": acc,
        "macro_precision": float(prec.mean()),
        "macro_recall": float(rec.mean()),
        "macro_f1": float(f1.mean()),
        "high_precision": float(prec[0]),
        "high_recall": float(rec[0]),
        "high_f1": float(f1[0]),
        "medium_precision": float(prec[1]),
        "medium_recall": float(rec[1]),
        "medium_f1": float(f1[1]),
        "low_precision": float(prec[2]),
        "low_recall": float(rec[2]),
        "low_f1": float(f1[2]),
        "elapsed_sec": round(elapsed_sec, 2),
        "confusion_matrix": cm.tolist(),
    }

    print(
        f"--> {model_name} LOVO Summary: Acc={acc:.4f} | Macro-F1={summary['macro_f1']:.4f} "
        f"| Low-Recall={summary['low_recall']:.4f} | Mean Val Loss={summary['mean_best_val_loss']:.4f}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="20-fold LOVO validation for candidate MLPs.")
    parser.add_argument("--data-dir", default="data", help="Root training data directory.")
    parser.add_argument(
        "--out-dir",
        default=os.path.join("models", "training data"),
        help="Directory to save training logs and comparison results.",
    )
    parser.add_argument(
        "--data-mode",
        choices=["original", "mirrored", "noisy", "all"],
        default="all",
        help="Which training folders to include (default: all).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(CANDIDATE_CONFIGS.keys()),
        default=list(CANDIDATE_CONFIGS.keys()),
        help="Candidate models to evaluate.",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--feature-dropout", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        # Avoid OpenMP thread contention/deadlocks on tiny tabular MLP batches
        torch.set_num_threads(1)
    print(f"Using device: {device} | data_mode={args.data_mode}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    orig_df, train_pool_df = load_datasets(args.data_dir, args.data_mode)
    print(
        f"Loaded {len(orig_df)} original valid frames across "
        f"{orig_df['source_video'].nunique()} videos | training pool={len(train_pool_df)} frames"
    )

    summaries = []
    for name in args.models:
        res = evaluate_model_lovo(
            name, CANDIDATE_CONFIGS[name], orig_df, train_pool_df, args.out_dir, args, device
        )
        summaries.append(res)

    # Save side-by-side comparison table & full JSON
    summaries_sorted = sorted(summaries, key=lambda d: d["macro_f1"], reverse=True)
    flat_rows = [{k: v for k, v in s.items() if k != "confusion_matrix"} for s in summaries_sorted]
    pd.DataFrame(flat_rows).to_csv(
        os.path.join(args.out_dir, "comparison_summary.csv"), index=False
    )

    report = {
        "config": vars(args),
        "device": str(device),
        "classes": CLASSES,
        "models": summaries_sorted,
        "recommended_winner": summaries_sorted[0]["model"],
    }
    with open(os.path.join(args.out_dir, "comparison_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nSaved comparison to '{args.out_dir}'. Best LOVO Macro-F1: {summaries_sorted[0]['model']}")


if __name__ == "__main__":
    main()
