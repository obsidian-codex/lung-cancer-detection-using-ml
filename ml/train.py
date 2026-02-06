"""
3D U-Net Training Orchestrator
------------------------------
Manages the training loop with specific optimizations for consumer-grade hardware.

Key Constraints & Solutions:
1. Memory: 8GB VRAM is insufficient for standard batch sizes in 3D.
   -> Solution: We use Gradient Accumulation to simulate a batch size of 8.
   -> Trade-off: Training takes longer (wall-clock time), but is stable.

2. Precision:
   -> We use Mixed Precision (AMP) where possible, but disable it if NaNs appear.
   -> Current Config: FP32 (Safe Mode).

3. Monitoring:
   -> Logs to JSON for the frontend dashboard.
   -> Tracks 'val_dice' for early stopping.
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from config import (
    BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS, LEARNING_RATE, WEIGHT_DECAY,
    NUM_EPOCHS, EARLY_STOPPING_PATIENCE, USE_MIXED_PRECISION,
    NUM_WORKERS, PIN_MEMORY, RANDOM_SEED,
    CHECKPOINT_DIR, LOG_DIR, LOG_INTERVAL, SAVE_INTERVAL, BEST_METRIC
)
from dataset import get_cached_datasets, check_cache_exists
from model import create_model
from losses import CombinedLoss, dice_coefficient


def set_seed(seed: int):
    """
    Enforce reproducibility.
    Critical for debugging regressions in model performance.
    """
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class TrainingLogger:
    """
    Handles logging to console, text file, and structured JSON.
    The JSON output is consumed by the separate frontend service.
    """
    
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.log_file = log_dir / "training.log"
        self.metrics_file = log_dir / "metrics.json"
        
        self.metrics = {
            "epochs": [],
            "best_val_dice": 0.0,
            "best_epoch": 0
        }
    
    def log(self, msg: str):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {msg}"
        print(line)
        
        with open(self.log_file, 'a') as f:
            f.write(line + "\n")
    
    def log_epoch(self, epoch: int, metrics: dict):
        """Update metrics history."""
        self.metrics["epochs"].append({
            "epoch": epoch,
            **metrics
        })
        
        val_dice = metrics.get("val_dice", 0)
        if val_dice > self.metrics["best_val_dice"]:
            self.metrics["best_val_dice"] = val_dice
            self.metrics["best_epoch"] = epoch
        
        # Atomic write would be better, but standard write is fine for this scale
        with open(self.metrics_file, 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def get_best_dice(self) -> float:
        return self.metrics["best_val_dice"]


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    grad_accumulation: int,
    use_amp: bool,
    logger: TrainingLogger
) -> dict:
    """
    Standard Training Loop with Gradient Accumulation.
    
    We accumulate gradients for N steps before calling optimizer.step().
    This mathematically simulates a larger batch size without the VRAM cost.
    """
    model.train()
    
    total_loss = 0.0
    total_dice_loss = 0.0
    total_focal_loss = 0.0
    total_dice_coeff = 0.0
    num_batches = 0
    
    optimizer.zero_grad()
    
    for batch_idx, (patches, masks) in enumerate(dataloader):
        patches = patches.to(device)
        masks = masks.to(device)
        
        # Mixed Precision Context
        with autocast(enabled=use_amp):
            outputs = model(patches)
            loss, dice_loss, focal_loss = criterion(outputs, masks)
            
            # Normalize loss implies averaging over the accumulated batch
            loss = loss / grad_accumulation
        
        # Backward pass (scaled if AMP is on)
        scaler.scale(loss).backward()
        
        # Optimizer Step only every N batches
        if (batch_idx + 1) % grad_accumulation == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        # Undo scaling for logging true loss values
        total_loss += loss.item() * grad_accumulation
        total_dice_loss += dice_loss.item()
        total_focal_loss += focal_loss.item()
        
        # Monitor Dice (no gradient needed)
        with torch.no_grad():
            dice = dice_coefficient(outputs, masks)
            total_dice_coeff += dice.item()
        
        num_batches += 1
        
        if (batch_idx + 1) % LOG_INTERVAL == 0:
            avg_loss = total_loss / num_batches
            avg_dice = total_dice_coeff / num_batches
            logger.log(f"  Item {batch_idx+1}/{len(dataloader)} - "
                      f"Loss: {avg_loss:.4f}, Dice: {avg_dice:.4f}")
    
    # Process remaining gradients
    if len(dataloader) % grad_accumulation != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()
    
    return {
        "train_loss": total_loss / num_batches,
        "train_dice_loss": total_dice_loss / num_batches,
        "train_focal_loss": total_focal_loss / num_batches,
        "train_dice": total_dice_coeff / num_batches
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool
) -> dict:
    """
    Validation Loop.
    """
    model.eval()
    
    total_loss = 0.0
    total_dice = 0.0
    num_batches = 0
    
    for patches, masks in dataloader:
        patches = patches.to(device)
        masks = masks.to(device)
        
        with autocast(enabled=use_amp):
            outputs = model(patches)
            loss, _, _ = criterion(outputs, masks)
        
        total_loss += loss.item()
        
        dice = dice_coefficient(outputs, masks)
        total_dice += dice.item()
        
        num_batches += 1
    
    return {
        "val_loss": total_loss / max(num_batches, 1),
        "val_dice": total_dice / max(num_batches, 1)
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict,
    path: Path,
    is_best: bool = False
):
    """
    Persist model state.
    We only keep the 'best' model by default to save space.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics
    }
    
    if is_best:
        torch.save(checkpoint, path / "best_model.pt")
        print(f"  -> Model Improved. Saved to best_model.pt (Dice: {metrics['val_dice']:.4f})")


def main():
    set_seed(RANDOM_SEED)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        
    # Initialize logger
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = LOG_DIR / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = TrainingLogger(run_dir)
    
    logger.log("=" * 60)
    logger.log("LUNA16 Nodule Segmentation Training")
    logger.log("=" * 60)
    
    # Check cache
    if not check_cache_exists():
        logger.log("CRITICAL: Cache not found. Run 'prepare_cache.py' first.")
        return
    
    # Load Data
    logger.log("Loading datasets...")
    train_ds, val_ds = get_cached_datasets(augment_train=True)
    
    if len(train_ds) == 0:
        logger.log("Error: Dataset is empty.")
        return
        
    logger.log(f"Training Samples: {len(train_ds)}")
    logger.log(f"Validation Samples: {len(val_ds)}")
    
    # DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )
    
    # Model
    logger.log("Initializing U-Net...")
    model = create_model()
    model = model.to(device)
    logger.log(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimize
    criterion = CombinedLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        verbose=True
    )
    
    scaler = GradScaler(enabled=USE_MIXED_PRECISION)
    
    # Status
    logger.log(f"Config: Batch={BATCH_SIZE}, Acc={GRADIENT_ACCUMULATION_STEPS}, LR={LEARNING_RATE}")
    
    best_val_dice = 0.0
    patience_counter = 0
    
    # Loop
    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()
        
        logger.log(f"\nEpoch {epoch}/{NUM_EPOCHS}")
        logger.log("-" * 20)
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler,
            device, GRADIENT_ACCUMULATION_STEPS, USE_MIXED_PRECISION, logger
        )
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, USE_MIXED_PRECISION)
        
        # Scheduler
        scheduler.step(val_metrics["val_dice"])
        
        # Report
        epoch_time = time.time() - epoch_start
        logger.log(f"Epoch Finished in {epoch_time:.1f}s")
        logger.log(f"  Train Loss: {train_metrics['train_loss']:.4f} | Dice: {train_metrics['train_dice']:.4f}")
        logger.log(f"  Val Loss:   {val_metrics['val_loss']:.4f}   | Dice: {val_metrics['val_dice']:.4f}")
        
        # Save
        all_metrics = {**train_metrics, **val_metrics}
        logger.log_epoch(epoch, all_metrics)
        
        is_best = val_metrics["val_dice"] > best_val_dice
        if is_best:
            best_val_dice = val_metrics["val_dice"]
            patience_counter = 0
        else:
            patience_counter += 1
            
        if is_best or epoch % SAVE_INTERVAL == 0:
            save_checkpoint(model, optimizer, epoch, all_metrics, CHECKPOINT_DIR, is_best)
            
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            logger.log(f"Early Stopping: No improvement for {patience_counter} epochs.")
            break
            
    logger.log(f"Done. Best Validation Dice: {best_val_dice:.4f}")

if __name__ == "__main__":
    main()
