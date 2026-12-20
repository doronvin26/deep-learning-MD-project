# Dataset & Augmentation Overview

This directory contains the push-up pose-landmark CSV datasets used for per-frame push-up phase classification (`High` / `Medium` / `Low`), along with offline augmented and class-balanced training tables.

---

## 1. Directory Structure

```text
data/
├── README.md                             # This file
├── *.csv                                 # 20 original training videos (6,077 valid frames) — UNTOUCHED
├── test set/
│   └── test_video_left_side.csv          # Held-out test set: Nadir right-to-left shifted (329 valid frames) — UNTOUCHED
└── augmented/
    ├── augmentation_summary.json         # Exact class counts & configuration (alpha=0.03, seed=42)
    ├── mirrored/                         # 20 mirrored CSVs (*_mirrored.csv, 6,077 valid frames)
    ├── noisy/                            # 40 noisy CSVs (*_noisy.csv & *_mirrored_noisy.csv, 12,154 valid frames)
    └── balanced_noisy/                   # 18 minority-class balancing CSVs (*_balance_noisy.csv, 5,164 valid frames)
```

---

## 2. Class Distribution & Frame Counts (`pushup_phase`)

Only valid labeled frames (`is_valid_frame == True`) are counted below:

| Folder | CSV Files | High | Medium | Low | Total Valid | Class Split (H / M / L) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `data/*.csv` *(Original Train)* | 20 | 2,456 | 2,061 | 1,560 | 6,077 | 40.4% / 33.9% / 25.7% |
| `data/augmented/mirrored/` | 20 | 2,456 | 2,061 | 1,560 | 6,077 | 40.4% / 33.9% / 25.7% |
| `data/augmented/noisy/` | 40 | 4,912 | 4,122 | 3,120 | 12,154 | 40.4% / 33.9% / 25.7% |
| `data/augmented/balanced_noisy/` | 18 | 0 | 1,580 | 3,584 | 5,164 | 0.0% / 30.6% / 69.4% |
| **Total Training Pool** | **98** | **9,824** | **9,824** | **9,824** | **29,472** | **33.3% / 33.3% / 33.3%** |
| `data/test set/` *(Held-Out Test)* | 1 | 118 | 150 | 61 | 329 | 35.9% / 45.6% / 18.5% |

*(Original training CSVs contain 7,772 total frames = 6,077 valid + 1,695 filtered; the test set contains 390 total frames = 329 valid + 61 filtered.)*

---

## 3. What Was Done During the Augmentation Phase

All augmented tables were generated offline by [`scripts/augment_data.py`](../scripts/augment_data.py) (`--alpha 0.03 --seed 42`) without modifying any original file in `data/` or `data/test set/`:

1. **Step 1 — Left–Right Mirroring (`augmented/mirrored/`):**
   - For each of the 20 original training CSVs, all raw MediaPipe landmarks were horizontally mirrored (`x → 1 - x`) and every `left_*` ↔ `right_*` landmark pair was swapped (matching `scripts/left_to_right.py`).
   - All hip-centered coordinates, 2D angles/distances/ratios, 3D biomechanical metrics, and temporal frame-delta features were then recomputed from the mirrored landmarks (matching `scripts/add_angles_to_csv.py`).
   - Full frame sequences were preserved before computing `delta_*` so temporal deltas remain exact.

2. **Step 2 — Uniform Gaussian Feature Noise (`augmented/noisy/`):**
   - Computed the global population standard deviation $\sigma_j$ (`ddof=0`) for each of the 34 canonical engineered features across all 6,077 valid rows of the 20 original training CSVs.
   - Created one noisy copy of every valid original CSV (`*_noisy.csv`) and every valid mirrored CSV (`*_mirrored_noisy.csv`) by adding independent Gaussian noise $\mathcal{N}(0, (0.03 \cdot \sigma_j)^2)$ to the 34 engineered features.

3. **Step 3 — Video-Balanced Class Balancing (`augmented/balanced_noisy/`):**
   - To fix the `High` / `Medium` / `Low` imbalance (40.4% / 33.9% / 25.7%), computed the exact class deficits against `High` (`9,824`): **+1,580 `Medium`** and **+3,584 `Low`**.
   - Sampled frames from the valid Original + Mirrored pool using video-balanced weights ($\propto \sqrt{n_{\text{video, class}}}$) so dynamic videos are well represented instead of being dominated by static `Low` videos (`3_partial_labels.csv`, `4_partial_labels.csv`).
   - Added fresh $\mathcal{N}(0, (0.03 \cdot \sigma_j)^2)$ noise to the 34 engineered features and saved per parent video (`*_balance_noisy.csv`), bringing the combined training pool to an exact **1 : 1 : 1** split (**9,824 per class**).

---

## 4. Schema Notes & Anti-Leakage Rules

- **Common columns:** All 20 training CSVs and `data/test set/test_video_left_side.csv` share **272 common columns** (33 raw landmarks, centered landmarks, 34 engineered features, labels). Note that `neck_angle` exists in the 20 training CSVs (273 cols) but **not** in the test set — exclude `neck_angle` when training/evaluating models.
- **Metadata columns in augmented CSVs:** Every augmented CSV adds `source_video` (parent CSV filename) and `aug_type` (`mirrored`, `noisy`, `mirrored_noisy`, or `balanced_noisy`).
- **LOVO Cross-Validation Rule:** When holding out video `X` for validation, evaluate **only** on original valid frames from `data/X`, and exclude all rows with `source_video == X` from training across all augmented folders.
- **Test Set Rule:** Never include `data/test set/test_video_left_side.csv` in training, scaling, or augmentation.
- **Ablation Runs:** Toggle folders progressively to measure each step's impact:
  1. `data/` only (6,077)
  2. `+ mirrored/` (12,154)
  3. `+ noisy/` (24,308)
  4. `+ balanced_noisy/` (29,472)
