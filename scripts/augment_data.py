"""
Offline Data Augmentation & Class-Balancing Pipeline for Push-Up Phase Classification.

Creates new CSV tables under `data/augmented/` without modifying any original files in
`data/` or `data/test set/`:
  1. `data/augmented/mirrored/`        - Raw landmarks flipped (x -> 1 - x, left <-> right)
                                         and all engineered features recomputed.
  2. `data/augmented/noisy/`           - Uniform Gaussian noise N(0, (alpha * sigma_j)^2)
                                         on engineered features (1x original + 1x mirrored).
  3. `data/augmented/balanced_noisy/`  - Video-balanced extra noisy copies for minority
                                         classes (Medium, Low) so combined training data
                                         reaches exact 1:1:1 class balance (33.3% each).

Every augmented row includes `source_video` and `aug_type` so Leave-One-Video-Out (LOVO)
cross-validation can cleanly exclude all augmented copies of any held-out video.
"""

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Exact 34 engineered features produced by scripts/add_angles_to_csv.py
# (present across all 20 training CSVs and the held-out test set)
ENGINEERED_FEATURES: List[str] = [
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

CLASSES = ("High", "Medium", "Low")


# ==============================================================================
# Step 1: Raw Landmark Mirroring + Full Feature Recomputation
# ==============================================================================

def _angle_2d_vec(df: pd.DataFrame, p1: str, p2: str, p3: str) -> np.ndarray:
    x1, y1 = df[f"{p1}_x"].to_numpy(float), df[f"{p1}_y"].to_numpy(float)
    x2, y2 = df[f"{p2}_x"].to_numpy(float), df[f"{p2}_y"].to_numpy(float)
    x3, y3 = df[f"{p3}_x"].to_numpy(float), df[f"{p3}_y"].to_numpy(float)
    rad = np.arctan2(y3 - y2, x3 - x2) - np.arctan2(y1 - y2, x1 - x2)
    ang = np.abs(np.degrees(rad))
    return np.where(ang > 180.0, 360.0 - ang, ang)


def _dist_2d_vec(df: pd.DataFrame, p1: str, p2: str) -> np.ndarray:
    dx = df[f"{p2}_x"].to_numpy(float) - df[f"{p1}_x"].to_numpy(float)
    dy = df[f"{p2}_y"].to_numpy(float) - df[f"{p1}_y"].to_numpy(float)
    return np.sqrt(dx * dx + dy * dy)


def _pts_3d(df: pd.DataFrame, name: str) -> np.ndarray:
    return np.column_stack([
        df[f"{name}_x"].to_numpy(float),
        df[f"{name}_y"].to_numpy(float),
        df[f"{name}_z"].to_numpy(float),
    ])


def _angle_3d_vec(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    v1 = p1 - p2
    v2 = p3 - p2
    v1_u = v1 / (np.linalg.norm(v1, axis=1, keepdims=True) + 1e-8)
    v2_u = v2 / (np.linalg.norm(v2, axis=1, keepdims=True) + 1e-8)
    dot = np.clip(np.sum(v1_u * v2_u, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(dot))


def _hip_line_error_3d_vec(
    shoulder_c: np.ndarray, hip_c: np.ndarray, ankle_c: np.ndarray
) -> np.ndarray:
    line_vec = ankle_c - shoulder_c
    line_len = np.linalg.norm(line_vec, axis=1, keepdims=True)
    safe_len = np.where(line_len < 1e-8, np.nan, line_len)
    line_dir = line_vec / safe_len
    vec_to_hip = hip_c - shoulder_c
    proj_len = np.sum(vec_to_hip * line_dir, axis=1, keepdims=True)
    proj_pt = shoulder_c + proj_len * line_dir
    diff = hip_c - proj_pt
    dist = np.linalg.norm(diff, axis=1)
    sign = np.where(diff[:, 1] > 0.0, 1.0, -1.0)
    return dist * sign


def mirror_raw_landmarks(df: pd.DataFrame) -> pd.DataFrame:
    """Flip raw landmark x -> 1 - x and swap every left_* <-> right_* raw landmark."""
    df_out = df.copy()
    landmarks = [
        c.replace("_visibility", "") for c in df.columns if c.endswith("_visibility")
    ]

    # Swap raw (x, y, z, visibility) between left_* and right_* landmark pairs
    raw_suffixes = ("_x", "_y", "_z", "_visibility")
    swapped = set()
    for lm in landmarks:
        if "left" in lm:
            other = lm.replace("left", "right")
            if other in landmarks and (lm, other) not in swapped:
                for suf in raw_suffixes:
                    c_l, c_r = f"{lm}{suf}", f"{other}{suf}"
                    df_out[c_l] = df[c_r]
                    df_out[c_r] = df[c_l]
                swapped.add((lm, other))

    # Mirror x-axis on all raw landmark *_x columns (1 - x)
    for lm in landmarks:
        col_x = f"{lm}_x"
        df_out[col_x] = 1.0 - df_out[col_x].to_numpy(float)

    return df_out


def recompute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute centered landmarks and all engineered features (exact add_angles_to_csv.py logic)."""
    df = df.copy()

    # Centered landmarks
    df["mid_hip_x"] = (df["left_hip_x"] + df["right_hip_x"]) / 2.0
    df["mid_hip_y"] = (df["left_hip_y"] + df["right_hip_y"]) / 2.0
    df["mid_hip_z"] = (df["left_hip_z"] + df["right_hip_z"]) / 2.0

    landmarks = [
        c.replace("_visibility", "") for c in df.columns if c.endswith("_visibility")
    ]
    for lm in landmarks:
        df[f"{lm}_centered_x"] = df[f"{lm}_x"] - df["mid_hip_x"]
        df[f"{lm}_centered_y"] = df[f"{lm}_y"] - df["mid_hip_y"]
        df[f"{lm}_centered_z"] = df[f"{lm}_z"] - df["mid_hip_z"]

    # 1. 2D angles, distances, torso-normalized ratios
    df["left_body_angle"] = _angle_2d_vec(df, "left_shoulder", "left_hip", "left_heel")
    df["right_body_angle"] = _angle_2d_vec(df, "right_shoulder", "right_hip", "right_heel")
    df["left_angle_elbow"] = _angle_2d_vec(df, "left_shoulder", "left_elbow", "left_wrist")
    df["right_angle_elbow"] = _angle_2d_vec(df, "right_shoulder", "right_elbow", "right_wrist")
    df["right_wrist_shoulder_hip"] = _angle_2d_vec(df, "right_wrist", "right_shoulder", "right_hip")
    df["left_wrist_shoulder_hip"] = _angle_2d_vec(df, "left_wrist", "left_shoulder", "left_hip")

    df["left_arm_distance"] = _dist_2d_vec(df, "left_shoulder", "left_wrist")
    df["right_arm_distance"] = _dist_2d_vec(df, "right_shoulder", "right_wrist")
    df["left_arm_index_shoulder"] = _dist_2d_vec(df, "left_shoulder", "left_index")
    df["right_arm_index_shoulder"] = _dist_2d_vec(df, "right_shoulder", "right_index")

    df["left_torso_px"] = _dist_2d_vec(df, "left_shoulder", "left_hip")
    df["right_torso_px"] = _dist_2d_vec(df, "right_shoulder", "right_hip")
    df["avg_torso_px"] = ((df["left_torso_px"] + df["right_torso_px"]) / 2.0).replace(0, np.nan)

    df["left_arm_ratio"] = df["left_arm_distance"] / df["avg_torso_px"]
    df["right_arm_ratio"] = df["right_arm_distance"] / df["avg_torso_px"]
    df["left_shoulder_elbow_y_norm"] = (df["left_shoulder_y"] - df["left_elbow_y"]) / df["avg_torso_px"]
    df["right_shoulder_elbow_y_norm"] = (df["right_shoulder_y"] - df["right_elbow_y"]) / df["avg_torso_px"]

    exp_l_hip = (df["left_shoulder_y"] + df["left_knee_y"]) / 2.0
    exp_r_hip = (df["right_shoulder_y"] + df["right_knee_y"]) / 2.0
    df["left_hip_deviation_norm"] = (df["left_hip_y"] - exp_l_hip) / df["avg_torso_px"]
    df["right_hip_deviation_norm"] = (df["right_hip_y"] - exp_r_hip) / df["avg_torso_px"]

    df["left_knee_angle"] = _angle_2d_vec(df, "left_hip", "left_knee", "left_ankle")
    df["right_knee_angle"] = _angle_2d_vec(df, "right_hip", "right_knee", "right_ankle")
    if "neck_angle" in df.columns:
        df["neck_angle"] = _angle_2d_vec(df, "nose", "left_shoulder", "left_hip")

    # 2. 3D biomechanical features
    ls, rs = _pts_3d(df, "left_shoulder"), _pts_3d(df, "right_shoulder")
    lh, rh = _pts_3d(df, "left_hip"), _pts_3d(df, "right_hip")
    la, ra = _pts_3d(df, "left_ankle"), _pts_3d(df, "right_ankle")
    le, re = _pts_3d(df, "left_elbow"), _pts_3d(df, "right_elbow")
    lw, rw = _pts_3d(df, "left_wrist"), _pts_3d(df, "right_wrist")

    shoulder_c = (ls + rs) / 2.0
    hip_c = (lh + rh) / 2.0
    ankle_c = (la + ra) / 2.0

    df["body_alignment_angle"] = _angle_3d_vec(shoulder_c, hip_c, ankle_c)
    df["hip_line_error"] = _hip_line_error_3d_vec(shoulder_c, hip_c, ankle_c)

    l_arm_len = np.linalg.norm(ls - le, axis=1) + np.linalg.norm(le - lw, axis=1)
    r_arm_len = np.linalg.norm(rs - re, axis=1) + np.linalg.norm(re - rw, axis=1)
    df["left_arm_compression"] = np.where(l_arm_len > 0, np.linalg.norm(ls - lw, axis=1) / l_arm_len, np.nan)
    df["right_arm_compression"] = np.where(r_arm_len > 0, np.linalg.norm(rs - rw, axis=1) / r_arm_len, np.nan)
    df["avg_arm_compression"] = (df["left_arm_compression"] + df["right_arm_compression"]) / 2.0

    df["elbow_symmetry"] = np.abs(df["left_angle_elbow"] - df["right_angle_elbow"])
    df["avg_elbow_angle"] = (df["left_angle_elbow"] + df["right_angle_elbow"]) / 2.0
    df["avg_body_angle"] = (df["left_body_angle"] + df["right_body_angle"]) / 2.0

    # 3. Temporal frame-delta features
    df["delta_left_elbow_angle"] = df["left_angle_elbow"] - df["left_angle_elbow"].shift(1)
    df["delta_right_elbow_angle"] = df["right_angle_elbow"] - df["right_angle_elbow"].shift(1)
    df["avg_delta_elbow_angle"] = (df["delta_left_elbow_angle"] + df["delta_right_elbow_angle"]) / 2.0
    df["delta_hip_line_error"] = df["hip_line_error"] - df["hip_line_error"].shift(1)
    df["delta_body_alignment_angle"] = df["body_alignment_angle"] - df["body_alignment_angle"].shift(1)

    temporal_cols = [
        "delta_left_elbow_angle",
        "delta_right_elbow_angle",
        "avg_delta_elbow_angle",
        "delta_hip_line_error",
        "delta_body_alignment_angle",
    ]
    df[temporal_cols] = df[temporal_cols].fillna(0.0)

    return df


# ==============================================================================
# Step 2: Gaussian Feature Noise + Video-Balanced Minority Oversampling
# ==============================================================================

def compute_global_feature_stds(
    train_dfs: Dict[str, pd.DataFrame], feature_cols: List[str]
) -> Dict[str, float]:
    """Compute population std (ddof=0, matching StandardScaler) per feature across valid train rows."""
    valid_parts = [
        df[df["is_valid_frame"] == True][feature_cols] for df in train_dfs.values()
    ]
    pooled = pd.concat(valid_parts, ignore_index=True)
    return {col: float(pooled[col].std(ddof=0)) for col in feature_cols}


def apply_gaussian_noise(
    df: pd.DataFrame,
    feature_stds: Dict[str, float],
    alpha: float,
    rng: np.random.Generator,
    aug_type: str,
) -> pd.DataFrame:
    """Keep valid labeled rows and add N(0, (alpha * sigma_j)^2) to engineered features."""
    out = df[df["is_valid_frame"] == True].copy().reset_index(drop=True)
    for col, sigma in feature_stds.items():
        if col in out.columns and sigma > 0.0:
            out[col] = out[col].to_numpy(float) + rng.normal(0.0, alpha * sigma, size=len(out))
    out["aug_type"] = aug_type
    return out


def allocate_video_balanced_counts(
    per_video_counts: Dict[str, int], target_extra: int
) -> Dict[str, int]:
    """
    Distribute `target_extra` samples across videos containing the class with weights
    proportional to sqrt(n_video_class), so dynamic videos aren't drowned out by
    long static videos.
    """
    eligible = {v: c for v, c in per_video_counts.items() if c > 0}
    if target_extra <= 0 or not eligible:
        return {}

    videos = sorted(eligible.keys())
    weights = np.array([np.sqrt(eligible[v]) for v in videos], dtype=float)
    raw = target_extra * (weights / weights.sum())
    alloc = np.floor(raw).astype(int)
    remainder = int(target_extra - alloc.sum())
    if remainder > 0:
        frac_order = np.argsort(-(raw - alloc))
        for idx in frac_order[:remainder]:
            alloc[idx] += 1

    return {v: int(a) for v, a in zip(videos, alloc) if a > 0}


def count_phases(dfs: List[pd.DataFrame]) -> Dict[str, int]:
    counts = {c: 0 for c in CLASSES}
    for df in dfs:
        valid = df[df["is_valid_frame"] == True]
        vc = valid["pushup_phase"].value_counts()
        for c in CLASSES:
            counts[c] += int(vc.get(c, 0))
    return counts


# ==============================================================================
# Main Pipeline
# ==============================================================================

def run_augmentation(data_dir: str, out_dir: str, alpha: float = 0.03, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)

    csv_paths = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_paths:
        raise FileNotFoundError(f"No training CSV files found directly under '{data_dir}'.")

    mirrored_dir = os.path.join(out_dir, "mirrored")
    noisy_dir = os.path.join(out_dir, "noisy")
    balanced_dir = os.path.join(out_dir, "balanced_noisy")
    for d in (mirrored_dir, noisy_dir, balanced_dir):
        os.makedirs(d, exist_ok=True)

    # Load original training CSVs (strictly read-only on `data/`)
    orig_dfs: Dict[str, pd.DataFrame] = {}
    for path in csv_paths:
        fname = os.path.basename(path)
        df = pd.read_csv(path)
        df["source_video"] = fname
        orig_dfs[fname] = df

    # Global per-feature std across all valid training frames
    feature_stds = compute_global_feature_stds(orig_dfs, ENGINEERED_FEATURES)

    # --------------------------------------------------------------------------
    # Step 1: Mirrored CSVs (flip raw landmarks + recompute engineered features)
    # --------------------------------------------------------------------------
    mirrored_dfs: Dict[str, pd.DataFrame] = {}
    for fname, df in orig_dfs.items():
        stem = Path(fname).stem
        df_mir = recompute_engineered_features(mirror_raw_landmarks(df))
        df_mir["source_video"] = fname
        df_mir["aug_type"] = "mirrored"
        df_mir.to_csv(os.path.join(mirrored_dir, f"{stem}_mirrored.csv"), index=False)
        mirrored_dfs[fname] = df_mir

    # --------------------------------------------------------------------------
    # Step 2: Uniform Gaussian Noise (1x on original + 1x on mirrored)
    # --------------------------------------------------------------------------
    noisy_dfs: List[pd.DataFrame] = []
    for fname in sorted(orig_dfs.keys()):
        stem = Path(fname).stem

        df_n_orig = apply_gaussian_noise(orig_dfs[fname], feature_stds, alpha, rng, "noisy")
        df_n_orig.to_csv(os.path.join(noisy_dir, f"{stem}_noisy.csv"), index=False)
        noisy_dfs.append(df_n_orig)

        df_n_mir = apply_gaussian_noise(
            mirrored_dfs[fname], feature_stds, alpha, rng, "mirrored_noisy"
        )
        df_n_mir.to_csv(os.path.join(noisy_dir, f"{stem}_mirrored_noisy.csv"), index=False)
        noisy_dfs.append(df_n_mir)

    # --------------------------------------------------------------------------
    # Step 2b: Video-Balanced Extra Noisy Copies for Minority Classes
    # --------------------------------------------------------------------------
    base_counts = {c: 0 for c in CLASSES}
    for sub in (count_phases(list(orig_dfs.values())), count_phases(list(mirrored_dfs.values())), count_phases(noisy_dfs)):
        for c in CLASSES:
            base_counts[c] += sub[c]

    target_per_class = max(base_counts.values())
    deficits = {c: target_per_class - base_counts[c] for c in CLASSES}

    # Build valid Original + Mirrored pool per video & class
    per_video_bal_rows: Dict[str, List[pd.DataFrame]] = {f: [] for f in orig_dfs.keys()}
    for cls in CLASSES:
        need = deficits[cls]
        if need <= 0:
            continue

        pool_by_video: Dict[str, pd.DataFrame] = {}
        counts_by_video: Dict[str, int] = {}
        for fname in sorted(orig_dfs.keys()):
            o_v = orig_dfs[fname]
            m_v = mirrored_dfs[fname]
            comb = pd.concat(
                [
                    o_v[(o_v["is_valid_frame"] == True) & (o_v["pushup_phase"] == cls)],
                    m_v[(m_v["is_valid_frame"] == True) & (m_v["pushup_phase"] == cls)],
                ],
                ignore_index=True,
            )
            pool_by_video[fname] = comb
            counts_by_video[fname] = len(comb)

        alloc = allocate_video_balanced_counts(counts_by_video, need)
        for fname, k_samples in alloc.items():
            pool = pool_by_video[fname]
            idx = rng.integers(0, len(pool), size=k_samples)
            sampled = pool.iloc[idx].reset_index(drop=True)
            noisy_sampled = apply_gaussian_noise(
                sampled, feature_stds, alpha, rng, "balanced_noisy"
            )
            per_video_bal_rows[fname].append(noisy_sampled)

    balanced_dfs: List[pd.DataFrame] = []
    for fname, parts in sorted(per_video_bal_rows.items()):
        if not parts:
            continue
        stem = Path(fname).stem
        df_bal = pd.concat(parts, ignore_index=True)
        df_bal.to_csv(os.path.join(balanced_dir, f"{stem}_balance_noisy.csv"), index=False)
        balanced_dfs.append(df_bal)

    # Summary & Verification
    summary = {
        "config": {"data_dir": data_dir, "out_dir": out_dir, "alpha": alpha, "seed": seed},
        "counts": {
            "original": count_phases(list(orig_dfs.values())),
            "mirrored": count_phases(list(mirrored_dfs.values())),
            "noisy": count_phases(noisy_dfs),
            "balanced_noisy": count_phases(balanced_dfs),
        },
        "global_feature_stds": feature_stds,
    }
    total = {
        c: sum(summary["counts"][k][c] for k in summary["counts"]) for c in CLASSES
    }
    summary["counts"]["total_combined"] = total

    with open(os.path.join(out_dir, "augmentation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Augmentation complete!")
    for name, cnts in summary["counts"].items():
        print(f"  {name:<16}: {cnts} (total={sum(cnts.values())})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate mirrored, noisy, and balanced training CSVs.")
    parser.add_argument("--data-dir", default="data", help="Directory containing original training CSVs.")
    parser.add_argument("--out-dir", default=os.path.join("data", "augmented"), help="Output directory.")
    parser.add_argument("--alpha", type=float, default=0.03, help="Gaussian noise scale relative to feature std.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    args = parser.parse_args()

    run_augmentation(args.data_dir, args.out_dir, alpha=args.alpha, seed=args.seed)
