# Deep Learning on Pose Landmarks for Per-Frame Push-Up Phase Classification

Technion — `0462017 Deep Learning` Project  
**Goal:** Replace the classical KNN per-frame push-up phase classifier (`High` / `Medium` / `Low`) from Project A (*A-EYE Trainer*) with PyTorch deep neural networks, paired with data augmentation and class balancing, evaluated under strict **20-fold Leave-One-Video-Out (LOVO)** cross-validation and a held-out **test set**.

---

## Project Structure

```text
.
├── README.md                  # Project progress & usage guide (this file)
├── requirements.txt           # Python dependencies
├── data/
│   ├── README.md              # Detailed dataset & augmentation documentation
│   ├── *.csv                  # 20 original training videos (6,077 valid frames) — untouched
│   ├── test set/
│   │   └── test_video_left_side.csv   # Held-out test set (Nadir shifted, 329 valid frames) — untouched
│   └── augmented/
│       ├── mirrored/          # 20 mirrored CSVs (6,077 valid frames)
│       ├── noisy/             # 40 noisy CSVs (12,154 valid frames)
│       ├── balanced_noisy/    # 18 class-balancing noisy CSVs (5,164 valid frames)
│       └── augmentation_summary.json
├── scripts/
│   ├── add_angles_to_csv.py   # Cloned feature-extraction script from Project A
│   ├── left_to_right.py       # Cloned coordinate-mirroring script from Project A
│   ├── augment_data.py        # Offline mirroring, Gaussian noise & class-balancing pipeline
│   ├── train_lovo.py          # 20-fold LOVO PyTorch training & validation loop
│   └── plot_results.py        # Generates presentation PNG charts
├── models/
│   ├── model.py               # SimpleMLP class + small_mlp, medium_mlp, deep_mlp
│   ├── training data/         # LOVO logs, epoch histories, fold metrics, confusion matrices & summaries
│   └── plots/                 # 5 presentation-ready PNG charts
└── guidline/                  # Course guidelines & approved project proposal
```

---

## What Has Been Completed

### 1. Data Preparation (Cloned Read-Only from Project A)
- Cloned all **20 labeled training CSVs** into `data/` (**7,772** total / **6,077** valid labeled frames: `High` 40.4%, `Medium` 33.9%, `Low` 25.7%).
- Cloned Nadir's right-to-left shifted video into `data/test set/test_video_left_side.csv` (**390** total / **329** valid frames) — kept strictly untouched for final evaluation.
- Cloned Project A data-processing scripts (`add_angles_to_csv.py`, `left_to_right.py`) into `scripts/`.
- Verified **34 canonical engineered biomechanical features** shared across all 21 CSVs (0 NaNs on valid rows; excluded `neck_angle`, which is absent in the test set).

### 2. Offline Data Augmentation & Class Balancing (`scripts/augment_data.py`)
Generated new CSV tables under `data/augmented/` (never editing originals), tagging every row with `source_video` and `aug_type` to prevent LOVO leakage:
- **Mirroring (`mirrored/`):** Flipped raw landmarks (`x → 1 - x`, swapped `left_*` ↔ `right_*`) and recomputed all centered landmarks, 2D/3D features, and temporal deltas (**+6,077** valid frames).
- **Gaussian Noise (`noisy/`):** Computed global training-set feature std $\sigma_j$ (`ddof=0`) and added $\mathcal{N}(0, (0.03 \cdot \sigma_j)^2)$ noise to valid rows of original and mirrored CSVs (**+12,154** valid frames).
- **Class Balancing (`balanced_noisy/`):** Sampled exact minority deficits (`+1,580 Medium`, `+3,584 Low`) using video-balanced weights ($\propto \sqrt{n_{\text{video, class}}}$) with fresh Gaussian noise (**+5,164** valid frames), bringing the combined training pool to an exact **1 : 1 : 1** split (**9,824 per class / 29,472 total**).

### 3. Candidate Neural Networks & 20-Fold LOVO Validation
Defined 3 `SimpleMLP` candidates in `models/model.py` (`FeatureDropout(0.1)` + `[Linear → BatchNorm1d → ReLU → Dropout]` blocks → 3-class logits) and evaluated all 3 in `scripts/train_lovo.py`:
- **Training setup:** `CrossEntropyLoss` (unweighted), `AdamW` (`lr=1e-3`, `weight_decay=1e-3`), `CosineAnnealingLR`, `batch_size=64`, max `50` epochs, early stopping (`patience=8` on val loss), per-fold `StandardScaler` fit on train only, excluding all rows with `source_video == val_video`.

#### 20-Fold LOVO Results vs. Project A KNN Baseline

| Model | Hidden Layers | Params | Mean Val Loss | Accuracy | Macro-F1 | High Rec | Med Rec | **Low Rec** |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`deep_mlp` (Winner)** | `256 → 128 → 64` | 51.2K | 0.7519 | **75.94%** | **0.7438** | **87.5%** | 72.1% | **62.7%** |
| `small_mlp` | `64 → 32` | 4.6K | **0.7390** | 75.68% | 0.7402 | 86.0% | **75.1%** | 60.2% |
| `medium_mlp` | `128 → 64` | 13.3K | 0.7525 | 74.76% | 0.7325 | 84.6% | 73.8% | 60.4% |
| *KNN Baseline (Project A)* | — | — | — | *74.87%* | *0.7201* | *91.5%* | *75.0%* | *48.6%* |

- All 3 MLPs outperformed the classical KNN baseline on **Macro-F1** and improved **`Low` Recall by +11.6 to +14.1 percentage points** (`48.6% → 62.7%`).
- **Key error-analysis finding:** `data/4_partial_labels.csv` alone accounted for **477 of 483 `Low → High` errors** across all models (matching KNN's error pattern).

### 4. Presentation Plots (`models/plots/`)
Generated 5 charts via `scripts/plot_results.py`:
1. `1_learning_curves.png` — Train/Val Loss, Val Accuracy, and Val Macro-F1 across epochs
2. `2_model_comparison.png` — All 3 MLPs vs. KNN baseline across metrics
3. `3_confusion_matrices.png` — 3×3 Confusion Matrix heatmaps (counts + %)
4. `4_per_video_accuracy.png` — Per-video LOVO accuracy across all 20 videos
5. `5_pr_roc_curves.png` — Precision-Recall and ROC curves for `deep_mlp`

---

## How to Run

```bash
pip install -r requirements.txt

# 1. Regenerate augmented & balanced CSVs (already committed in data/augmented/)
python scripts/augment_data.py

# 2. Run 20-fold LOVO validation for all 3 candidates
python scripts/train_lovo.py

# 3. Generate presentation plots into models/plots/
python scripts/plot_results.py
```

---

## Next Steps

1. Inspect `data/4_partial_labels.csv` (check labels / camera angle causing 477 `Low → High` errors).
2. Write `scripts/train_final.py` to train one fresh **`deep_mlp`** + `StandardScaler` on all 20 training videos (~10–15 epochs) and save the checkpoint (`models/deep_mlp_final.pt`).
3. Evaluate the final model **once** on the untouched **test set** (`data/test set/test_video_left_side.csv`).
4. Run augmentation ablation experiments (`--data-mode original|mirrored|noisy|all`) for the final report.
