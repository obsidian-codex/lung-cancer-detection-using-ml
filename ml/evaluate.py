"""
Evaluation Pipeline
-------------------
Computes component-level metrics for the node segmentation model.

Design Decision:
We explicitly ignore "Accuracy" as a metric. In a dataset with >99.9% background,
a model predicting all-zeros would achieve 99.9% accuracy but 0% sensitivity.
Instead, we focus on:
1. Sensitivity (Recall): Critical for screening. Missed nodules are unacceptable.
2. False Positive Rate: Must be managed, but is secondary to Sensitivity at Stage-1.
3. Dice Score: Measures volumetric overlap quality.
"""

import os
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict
from tqdm import tqdm
from scipy import ndimage

from config import (
    CHECKPOINT_DIR, PATCH_SIZE, 
    TRAIN_SUBSETS, VAL_SUBSETS
)
from dataset import get_cached_datasets, CachedLUNA16Dataset
from model import create_model

# Evaluation Thresholds
# Empirically determined to balance Recall vs False Positives
PROB_THRESHOLD = 0.5  
MIN_VOXELS = 50 


def apply_post_processing(
    pred_prob: np.ndarray,
    input_patch: np.ndarray = None,
    threshold: float = 0.5,
    min_size: int = 6 
) -> np.ndarray:
    """
    Applies morphological operations to refine predictions.
    
    Pipeline:
    1. Binarization at confidence threshold.
    2. Connected Components Labeling.
    3. Small Object Removal (removes noise < min_size voxels).
    
    Note: Intensity Masking was evaluated but removed as it inadvertently 
    filtered out valid Ground Glass Opacities (GGOs).
    """
    # 1. Threshold
    binary_mask = pred_prob > threshold
    
    # 2. connected components
    labeled_mask, num_features = ndimage.label(binary_mask)
    
    # 3. Size filtering
    if num_features > 0:
        sizes = ndimage.sum(binary_mask, labeled_mask, range(num_features + 1))
        
        # Identify tiny islands
        mask_size = sizes < min_size
        remove_pixel = mask_size[labeled_mask]
        
        # Zero out small objects
        binary_mask[remove_pixel] = 0
        
    return binary_mask.astype(np.int32)


def compute_metrics_per_sample(
    pred_prob: np.ndarray,
    true_mask: np.ndarray,
    input_patch: np.ndarray,
    threshold: float = 0.5,
    post_process: bool = True
) -> Dict:
    """
    Computes segmentation metrics for a single sample.
    """
    if post_process:
        pred_binary = apply_post_processing(
            pred_prob, 
            input_patch=input_patch, 
            threshold=threshold, 
            min_size=64
        )
    else:
        pred_binary = (pred_prob > threshold).astype(np.int32)

    true_binary = (true_mask > 0.5).astype(np.int32)
    
    # 1. Dice Coefficient (Shape Match)
    intersection = np.sum(pred_binary * true_binary)
    union = np.sum(pred_binary) + np.sum(true_binary)
    dice = (2.0 * intersection) / (union + 1e-6)
    
    # 2. Sensitivity (Hit/Miss)
    has_nodule = np.sum(true_binary) > 0
    detected = False
    
    if has_nodule:
        # Any overlap constitutes a "Hit" for Stage-1 purposes
        if intersection > 0:
            detected = True
    
    # 3. False Positives
    # Defined as predicted volume in a ground-truth negative sample
    is_fp_scan = False
    if not has_nodule and np.sum(pred_binary) > MIN_VOXELS:
        is_fp_scan = True
        
    return {
        "dice": dice,
        "has_nodule": has_nodule,
        "detected": detected,
        "pred_vol": np.sum(pred_binary),
        "true_vol": np.sum(true_binary),
        "is_fp_scan": is_fp_scan
    }


def run_threshold_sweep(
    model_path: Path,
    dataset: CachedLUNA16Dataset,
    device: torch.device
):
    print(f"Loading model from {model_path}...")
    model = create_model()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Selected operational point
    THRESH = 0.95
    print(f"Running COMPARATIVE evaluation at Threshold {THRESH}")
    print("Comparing: Raw Output vs Post-Processed")
    
    all_preds = []
    all_masks = []
    all_inputs = []
    
    print("Generating predictions...")
    with torch.no_grad():
        for i in tqdm(range(len(dataset))):
            patch, mask = dataset[i]
            patch_gpu = patch.unsqueeze(0).to(device)
            output = model(patch_gpu)
            pred = output.cpu().numpy()[0, 0]
            
            all_preds.append(pred)
            all_masks.append(mask.numpy()[0])
            all_inputs.append(patch.numpy()[0])
            
    print("\n" + "="*80)
    print(f"{'Metric':<20} | {'Raw Model':<15} | {'Post-Processed':<15} | {'Change':<15}")
    print("-" * 80)
    
    # Compute Raw Stats
    raw_stats = [compute_metrics_per_sample(p, m, inp, THRESH, False) for p, m, inp in zip(all_preds, all_masks, all_inputs)]
    
    # Compute Post-Processed Stats
    pp_stats = [compute_metrics_per_sample(p, m, inp, THRESH, True) for p, m, inp in zip(all_preds, all_masks, all_inputs)]
    
    def get_summary(stats):
        avg_dice = np.mean([s['dice'] for s in stats])
        
        # Sensitivity
        tp = sum(1 for s in stats if s['has_nodule'] and s['detected'])
        fn = sum(1 for s in stats if s['has_nodule'] and not s['detected'])
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        # False Positives
        neg_samples = sum(1 for s in stats if not s['has_nodule'])
        fp_scans = sum(1 for s in stats if s['is_fp_scan'])
        
        return avg_dice, sens, fp_scans, neg_samples
        
    r_dice, r_sens, r_fp, r_neg = get_summary(raw_stats)
    p_dice, p_sens, p_fp, p_neg = get_summary(pp_stats)
    
    print(f"{'Dice (Shape)':<20} | {r_dice:<15.4f} | {p_dice:<15.4f} | {(p_dice-r_dice):<+15.4f}")
    print(f"{'Sensitivity':<20} | {r_sens*100:<15.2f}% | {p_sens*100:<15.2f}% | {(p_sens-r_sens)*100:<+15.2f}%")
    print(f"{'FPs (Neg Set)':<20} | {r_fp}/{r_neg:<15} | {p_fp}/{p_neg:<15} | {p_fp-r_fp:<+15}")
    print("-" * 80)
    
    print("\nInterpretation:")
    if p_sens >= r_sens:
        print("-> Post-processing maintained sensitivity.")
    else:
        print("-> Warning: Post-processing reduced sensitivity.")
        
    if p_dice > r_dice:
        print("-> Dice score improved (noise reduction successful).")
        
    print(f"\nLocked Post-Processing Params:")
    print("- Threshold: 0.95")
    print("- Min Clump Size: 64 voxels")
    
    return p_dice

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = CHECKPOINT_DIR / "best_model.pt"
    train_ds, val_ds = get_cached_datasets()
    
    print("\n--- Comparative Evaluation ---")
    run_threshold_sweep(model_path, val_ds, device)
