"""
LUNA16 Dataset Loader
---------------------
Loads preprocessed tensors from the cache directory.

Rationale:
Parsing raw .mhd/.raw files on-the-fly is CPU-bound and creates a bottleneck.
We pre-generate 64x64x32 crops saves to disk, allowing the DataLoader 
to simply read tensors, maximizing GPU utilization.
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Tuple, Optional

from config import OUTPUT_DIR, PATCH_SIZE, RANDOM_SEED


# Cache location
CACHE_DIR = OUTPUT_DIR / "preprocessed_cache"
TRAIN_CACHE = CACHE_DIR / "train"
VAL_CACHE = CACHE_DIR / "val"


class CachedLUNA16Dataset(Dataset):
    """
    Pytorch Dataset for pointing to cached .pt files.
    
    Structure:
    Each file contains a dictionary: {'patch': tensor, 'mask': tensor, 'uid': str}
    """
    
    def __init__(self, cache_dir: Path, augment: bool = False):
        self.cache_dir = Path(cache_dir)
        self.augment = augment
        
        # Fast file listing using glob
        self.sample_files = sorted(self.cache_dir.glob("sample_*.pt"))
        
        if len(self.sample_files) == 0:
            print(f"Error: Cache directory {cache_dir} is empty.")
            print("Run 'ml/prepare_cache.py' to generate data.")
        
        # Load metadata if available (for class weighting statistics)
        meta_path = self.cache_dir / "cache_meta.json"
        if meta_path.exists():
            with open(meta_path) as f:
                self.cache_meta = json.load(f)
        else:
            self.cache_meta = {}
            
    def __len__(self) -> int:
        return len(self.sample_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Loads tensor from disk.
        """
        try:
            sample = torch.load(self.sample_files[idx])
            patch = sample['patch']
            mask = sample['mask']
            
            if self.augment:
                patch, mask = self._apply_augmentation(patch, mask)
            
            return patch, mask
        except Exception as e:
            # Corrupted file handling
            print(f"Error loading {self.sample_files[idx]}: {e}")
            # Return zeros to avoid crashing the training loop
            return torch.zeros((1, 64, 64, 32)), torch.zeros((1, 64, 64, 32))
    
    def _apply_augmentation(
        self,
        patch: torch.Tensor,
        mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Simple 3D Augmentations.
        
        We avoid complex affine transforms (rotation/scaling) on the fly
        because they are computationally expensive in 3D and introduce interpolation artifacts.
        Flips and intensity shifts are cheap and effective.
        """
        # 1. Geometric Flips
        # H-flip
        if torch.rand(1).item() < 0.5:
            patch = torch.flip(patch, dims=[2])
            mask = torch.flip(mask, dims=[2])
        
        # V-flip
        if torch.rand(1).item() < 0.5:
            patch = torch.flip(patch, dims=[1])
            mask = torch.flip(mask, dims=[1])
        
        # Depth-flip (Z-axis) - Kept probability lower as anatomy is directional
        if torch.rand(1).item() < 0.3:
            patch = torch.flip(patch, dims=[3])
            mask = torch.flip(mask, dims=[3])
        
        # 2. Intensity Augmentations
        # Brightness shift
        if torch.rand(1).item() < 0.3:
            shift = torch.rand(1).item() * 0.2 - 0.1  # [-0.1, 0.1]
            patch = torch.clamp(patch + shift, 0, 1)
        
        # Contrast scale
        if torch.rand(1).item() < 0.3:
            scale = 0.9 + torch.rand(1).item() * 0.2  # [0.9, 1.1]
            patch = torch.clamp(patch * scale, 0, 1)
        
        return patch, mask


def get_cached_datasets(augment_train: bool = True) -> Tuple[CachedLUNA16Dataset, CachedLUNA16Dataset]:
    """
    Returns standard train/val splits based on cache directories.
    """
    train_ds = CachedLUNA16Dataset(
        cache_dir=TRAIN_CACHE,
        augment=augment_train
    )
    
    val_ds = CachedLUNA16Dataset(
        cache_dir=VAL_CACHE,
        augment=False
    )
    
    return train_ds, val_ds


def check_cache_exists() -> bool:
    """Verifies that the cache directories contain data."""
    train_exists = TRAIN_CACHE.exists() and len(list(TRAIN_CACHE.glob("*.pt"))) > 0
    val_exists = VAL_CACHE.exists() and len(list(VAL_CACHE.glob("*.pt"))) > 0
    return train_exists and val_exists


if __name__ == "__main__":
    if check_cache_exists():
        train_ds, val_ds = get_cached_datasets()
        print(f"Cache Verification Passed.")
        print(f"Training Samples: {len(train_ds)}")
        print(f"Validation Samples: {len(val_ds)}")
    else:
        print("Cache Verification Failed. Run 'ml/prepare_cache.py'.")
