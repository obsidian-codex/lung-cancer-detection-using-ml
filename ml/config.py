"""
Stage-1 Lung Nodule Screening Configuration
------------------------------------------
Welcome to the control center. 
These settings are calibrated for an NVIDIA RTX 4060 (8GB VRAM). 

Portability Note:
- Paths are relative by default.
- Dataset location can be overridden via `LUNA16_DATASET_DIR` env var.
"""

import os
import sys
from pathlib import Path

# =============================================================================
# PATHS (The Boring Part)
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent

# Dataset Location Strategy:
# 1. Check environment variable LUNA16_DATASET_DIR
# 2. Fallback to local default (PROJECT_ROOT/dataset/archive/LUNA_16)
#
# Why? Because nobody keeps 100GB datasets inside their git repo.
env_dataset_path = os.environ.get("LUNA16_DATASET_DIR")

if env_dataset_path:
    DATASET_ROOT = Path(env_dataset_path)
    if not DATASET_ROOT.exists():
        print(f"WARNING: Env var LUNA16_DATASET_DIR set to {env_dataset_path}, but it doesn't exist.")
else:
    # Default structure for local dev
    DATASET_ROOT = PROJECT_ROOT / "dataset" / "archive" / "LUNA_16"

ANNOTATIONS_CSV = DATASET_ROOT / "annotations.csv"

# Everything interesting lands here
# We keep outputs local to the project so you can delete them easily.
OUTPUT_DIR = PROJECT_ROOT / "ml" / "outputs"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
LOG_DIR = OUTPUT_DIR / "logs"

# Ensure the directories exist so the code doesn't crash 2 hours into training
for dir_path in [OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# =============================================================================
# DATA SPLIT
# =============================================================================
# LUNA16 is pre-split into 10 subsets. We respect this to avoid data leakage.
# Subsets 0-7: Training (Learning what a nodule looks like)
# Subsets 8-9: Validation (Proving we didn't just memorize the training set)
TRAIN_SUBSETS = [0, 1, 2, 3, 4, 5, 6, 7]
VAL_SUBSETS = [8, 9]

# --- Voxel Dimensions ---
# Standard CT slice is 512x512.
SLICE_WIDTH = 512
SLICE_HEIGHT = 512

# --- Model Input Config ---
# We extract 64x64x32 patches. 
# Why 32 depth? It captures enough context for a typical nodule without OOMing the GPU.
# If you drop this below 16 for a model, you might miss the Z-axis structure.
PATCH_SIZE = (64, 64, 32)  # (H, W, D)

# Sanity check constraint: scans with fewer than 32 slices are basically useless for 3D context.
MIN_SLICES = 32

# =============================================================================
# PREPROCESSING MAGIC
# =============================================================================
# Hounsfield Units (HU) - The physics of CT scans
# Air is -1000. Water is 0. Bone is +1000.
# Lung tissue lives in the shadowy valley between -1000 and -200.
# We clip everything else because we don't care about ribs or empty space.
HU_MIN = -1000
HU_MAX = 400  # Cap at 400 to catch dense nodules but ignore bone brightness

# After windowing, we normalize to [0, 1] because Neural Networks hate large integers.

# =============================================================================
# MODEL ARCHITECTURE
# =============================================================================
# Using a standard 3D U-Net. 
# "Simple is better than complex" for medical segmentation reliability.
MODEL_CONFIG = {
    "in_channels": 1,       # Just the CT channel (grayscale)
    "out_channels": 1,      # Probability map (0=background, 1=nodule)
    "base_filters": 32,     # Start small to save VRAM. 32 -> 64 -> 128 -> 256
    "num_levels": 4,        # Depth of the U-Net. 4 works well for 64^3 inputs
    "dropout": 0.1,         # A little bit of dropout prevents overconfidence
}

# =============================================================================
# TRAINING HYPERPARAMETERS
# =============================================================================
# BATCH_SIZE = 2 ???
# Yes. 3D volumes are huge. A batch of 2 is all that fits in 8GB VRAM with these gradients.
# We fake a larger batch size using Gradient Accumulation.
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4  # Effective Batch Size = 2 * 4 = 8

# Learning Rate: 1e-4 is the "safe" zone. 
# 1e-3 often explodes gradients in 3D models.
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4  # AdamW standard, keeps weights from exploding

NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10  # If loss doesn't improve for 10 epochs, stop wasting electricity

# Loss Function Engineering
# We care WAY more about recall (finding nodules) than precision (finding only nodules).
# So we weight Dice Loss heavily.
DICE_WEIGHT = 1.0
FOCAL_WEIGHT = 0.5
FOCAL_GAMMA = 2.0  # Tells the loss to focus on the "hard" pixels

# =============================================================================
# AUGMENTATION
# =============================================================================
# Medical data augmentation should be gentle. 
# Twisting a lung 90 degrees is anatomically questionable.
AUGMENTATION = {
    "enable": True,
    "flip_prob": 0.5,           # Mirroring is safe
    "rotation_range": 10,       # +/- 10 degrees is realistic patient misalignment
    "intensity_shift": 0.1,     # Scanner calibration variance
}

# =============================================================================
# HARDWARE TUNING
# =============================================================================
# Mixed Precision (FP16): Usually great, but sometimes causes NaNs in Dice Loss.
# We disabled it for stability. If you feel brave, turn it back on.
USE_MIXED_PRECISION = False

# OS-Specific Process Tuning
# Windows spawning overhead is huge, so we keep workers low.
# Linux can handle more.
if sys.platform == "win32":
    NUM_WORKERS = 2  
else:
    NUM_WORKERS = 4

PIN_MEMORY = True    # Zoom zoom for GPU transfers
RANDOM_SEED = 42     # The answer to life, the universe, and reproducible training

# =============================================================================
# LOGGING
# =============================================================================
LOG_INTERVAL = 10 
SAVE_INTERVAL = 1
BEST_METRIC = "val_dice"  # We chase Dice, but we monitor Recall closely.
