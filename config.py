# ============================================================
#  config.py  –  Central configuration for Waste-CNN project
# ============================================================

import os
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
DATA_DIR    = BASE_DIR / "dataset"          # root dataset folder
TRAIN_DIR   = DATA_DIR / "train"
VAL_DIR     = DATA_DIR / "val"    # consolidate_dataset.py writes to val/
TEST_DIR    = DATA_DIR / "test"
WEIGHTS_DIR = BASE_DIR / "weights"
LOGS_DIR    = BASE_DIR / "logs"
RESULTS_DIR = BASE_DIR / "results"

for d in (WEIGHTS_DIR, LOGS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── Dataset ──────────────────────────────────────────────────
# Expected folder layout under DATA_DIR:
#   dataset/
#     train/
#       class_name_1/  img1.jpg  img2.jpg ...
#       class_name_2/  ...
#     val/
#       class_name_1/  ...
#     test/            (optional)
#       class_name_1/  ...
#
# If you only have a single flat folder, set SPLIT_DATASET=True
# and the pipeline will auto-split for you.
SPLIT_DATASET    = False   # set True to auto-split a single folder
SPLIT_RATIOS     = (0.70, 0.15, 0.15)   # train / val / test

IMG_SIZE         = 224      # input resolution (pixels, square)
MEAN             = (0.485, 0.456, 0.406)   # ImageNet normalisation
STD              = (0.229, 0.224, 0.225)

# ── Training ─────────────────────────────────────────────────
BATCH_SIZE       = 32          # WasteNet is larger; reduce if OOM → 16
NUM_EPOCHS       = 60
LEARNING_RATE    = 5e-4
LR_SCHEDULER     = "cosine"
WEIGHT_DECAY     = 1e-4
NUM_WORKERS      = 0           # MUST be 0 on Windows
PIN_MEMORY       = True
EARLY_STOP_PATIENCE = 12

# ── Model ────────────────────────────────────────────────────
MODEL_NAME       = "WasteNet"
PRETRAINED       = True
DROPOUT          = 0.4
BACKBONE         = "wastenet"  # "wastenet" | "resnet50" | "efficientnet_b0" | "custom"

# ── Augmentation ─────────────────────────────────────────────
# (now controlled inside dataset.py per visual property)
RANDOM_HFLIP     = 0.5
RANDOM_VFLIP     = 0.3
COLOR_JITTER     = 0.4
RANDOM_ROTATION  = 20
RANDOM_ERASING   = 0.25

# ── Mixup ────────────────────────────────────────────────────
MIXUP_ALPHA      = 0.3         # set 0.0 to disable mixup

# ── Inference / webcam ───────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.55
WEBCAM_SOURCE        = 0          # 0 = default webcam
WEBCAM_DISPLAY_SIZE  = (960, 540)

# ── Misc ─────────────────────────────────────────────────────
SEED             = 42
DEVICE           = "auto"   # "auto" | "cuda" | "cpu"

# Derived – filled at import time
BEST_WEIGHTS = WEIGHTS_DIR / f"{MODEL_NAME}_best.pth"
LAST_WEIGHTS = WEIGHTS_DIR / f"{MODEL_NAME}_last.pth"
