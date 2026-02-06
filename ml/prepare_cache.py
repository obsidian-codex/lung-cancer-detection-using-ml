"""
Preprocessing Cache Generator
-----------------------------
Offline preprocessing pipeline for LUNA16/DICOM data.

Rationale:
DICOM/MHD parsing is I/O intensive and heavily CPU-bound.
Performing this on-the-fly during training starves the GPU.
We effectively "compile" the dataset into pre-processed .pt tensors 
(crop, window, normalize) to maximize training throughput.
"""

import os
import sys
import csv
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import json
from collections import defaultdict

from config import (
    DATASET_ROOT, ANNOTATIONS_CSV, TRAIN_SUBSETS, VAL_SUBSETS,
    SLICE_WIDTH, SLICE_HEIGHT, PATCH_SIZE, MIN_SLICES,
    OUTPUT_DIR, HU_MIN, HU_MAX
)
from preprocessing import preprocess_ct_volume, extract_patch, create_spherical_mask

# Cache directories
CACHE_DIR = OUTPUT_DIR / "preprocessed_cache"
TRAIN_CACHE = CACHE_DIR / "train"
VAL_CACHE = CACHE_DIR / "val"


def load_annotations(csv_path: Path) -> Dict[str, List[dict]]:
    """
    Parses LUNA16 annotations.csv.
    Returns: Dict mapping SeriesUID -> List of Nodule Metadata.
    """
    annotations = {}
    
    if not csv_path.exists():
        print(f"Error: Annotations file missing at {csv_path}")
        sys.exit(1)

    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            uid = row['seriesuid']
            if uid not in annotations:
                annotations[uid] = []
            
            annotations[uid].append({
                'x': float(row['coordX']),
                'y': float(row['coordY']),
                'z': float(row['coordZ']),
                'diameter': float(row['diameter_mm'])
            })
    
    return annotations


def find_patient_folders(subset_dirs: List[int]) -> Dict[str, Tuple[Path, int]]:
    """
    Indexes the dataset directory structure.
    Returns: { 'SeriesUID': (Path, SubsetID) }
    """
    patients = {}
    
    for subset_idx in subset_dirs:
        subset_path = DATASET_ROOT / f"subset{subset_idx}"
        if not subset_path.exists():
            print(f"Warning: subset{subset_idx} not found at {subset_path}")
            continue
            
        for patient_folder in subset_path.iterdir():
            if patient_folder.is_dir():
                patients[patient_folder.name] = (patient_folder, subset_idx)
    
    return patients


def load_ct_volume(patient_folder: Path) -> Optional[np.ndarray]:
    """
    Reconstructs 3D volume from raw slices.
    Applies -1024 offset to correct signed/unsigned integer representation issues common in MHD/Raw.
    """
    raw_files = list(patient_folder.glob("*.raw"))
    
    def get_slice_num(f):
        try:
            return int(f.stem)
        except:
            return -1
    
    raw_files = [f for f in raw_files if get_slice_num(f) >= 0]
    raw_files.sort(key=get_slice_num)
    
    if len(raw_files) < MIN_SLICES:
        return None
    
    slices = []
    for raw_file in raw_files:
        try:
            slice_data = np.fromfile(raw_file, dtype=np.uint16)
            slice_data = slice_data.reshape((SLICE_HEIGHT, SLICE_WIDTH))
            slices.append(slice_data)
        except Exception:
            continue
    
    if len(slices) < MIN_SLICES:
        return None
    
    # Stack and correct offset
    volume = np.stack(slices, axis=-1).astype(np.float32)
    volume = volume - 1024  
    
    return volume


def world_to_voxel(
    world_coords: Tuple[float, float, float],
    volume_shape: Tuple[int, int, int],
    spacing: Tuple[float, float, float] = (0.7, 0.7, 2.0)
) -> Tuple[int, int, int]:
    """
    Converts physical coordinates (mm) to voxel indices.
    Note: Y-axis inversion is standard in this dataset's reference frame.
    """
    vol_h, vol_w, vol_d = volume_shape
    wx, wy, wz = world_coords
    sy, sx, sz = spacing
    
    # Simple affine transform (assuming centered origin for challenge data)
    voxel_x = int(vol_w // 2 + wx / sx)
    voxel_y = int(vol_h // 2 - wy / sy)
    voxel_z = int(vol_d // 2 + wz / sz)
    
    # Clamp
    voxel_x = max(0, min(vol_w - 1, voxel_x))
    voxel_y = max(0, min(vol_h - 1, voxel_y))
    voxel_z = max(0, min(vol_d - 1, voxel_z))
    
    return (voxel_y, voxel_x, voxel_z)


def extract_nodule_patch(
    volume: np.ndarray,
    nodule: dict,
    patch_size: Tuple[int, int, int],
    spacing: Tuple[float, float, float] = (0.7, 0.7, 2.0)
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Core extraction logic.
    1. Mapping coordinates
    2. Patch extraction
    3. Windowing/Normalization
    4. Mask generation
    """
    world_coords = (nodule['x'], nodule['y'], nodule['z'])
    center = world_to_voxel(world_coords, volume.shape, spacing)
    
    patch = extract_patch(volume, center, patch_size, pad_value=HU_MIN)
    patch = preprocess_ct_volume(patch, HU_MIN, HU_MAX)
    
    # Rasterize spherical mask
    radius_mm = nodule['diameter'] / 2
    mask = create_spherical_mask(
        patch_size,
        center=(patch_size[0]//2, patch_size[1]//2, patch_size[2]//2),
        radius=radius_mm,
        spacing=spacing
    )
    
    meta = {
        'world_coords': world_coords,
        'voxel_coords': center,
        'diameter_mm': nodule['diameter'],
        'radius_mm': radius_mm
    }
    
    return patch, mask, meta


def generate_cache(
    subset_indices: List[int],
    output_dir: Path,
    patch_size: Tuple[int, int, int] = PATCH_SIZE,
    include_negatives: bool = True,
    negative_ratio: float = 0.3
):
    """
    Iterates over selected subsets and persists tensors to disk.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    annotations = load_annotations(ANNOTATIONS_CSV)
    patients = find_patient_folders(subset_indices)
    
    if len(patients) == 0:
        print("Error: No patient data found. Check DATASET_ROOT configuration.")
        return

    # Map Annotations to Patient Files
    matched = []
    for seriesuid, nodules in annotations.items():
        series_parts = seriesuid.split('.')
        potential_ids = [series_parts[-1], ''.join(series_parts[-3:])]
        
        for patient_name, (patient_path, subset_idx) in patients.items():
            for pid in potential_ids:
                if pid in patient_name or patient_name in seriesuid:
                    for nodule in nodules:
                        matched.append({
                            'seriesuid': seriesuid,
                            'patient_name': patient_name,
                            'patient_path': patient_path,
                            'subset': subset_idx,
                            'nodule': nodule
                        })
                    break
    
    print(f"Generating cache for {len(patients)} patients in subsets {subset_indices}...")
    
    sample_idx = 0
    stats = {
        'positive': 0,
        'negative': 0,
        'skipped': 0,
        'nodule_sizes': []
    }
    
    # Group processing by patient to minimize I/O
    by_patient = defaultdict(list)
    for m in matched:
        by_patient[m['patient_name']].append(m)
    
    for patient_name, patient_nodules in tqdm(by_patient.items(), desc="Processing"):
        patient_path = patient_nodules[0]['patient_path']
        
        volume = load_ct_volume(patient_path)
        if volume is None:
            stats['skipped'] += len(patient_nodules)
            continue
        
        # Positive Samples
        for item in patient_nodules:
            nodule = item['nodule']
            try:
                patch, mask, meta = extract_nodule_patch(volume, nodule, patch_size)
                
                if mask.sum() < 1:
                    stats['skipped'] += 1
                    continue
                
                sample = {
                    'patch': torch.from_numpy(patch).unsqueeze(0),
                    'mask': torch.from_numpy(mask).unsqueeze(0),
                    'meta': {
                        'seriesuid': item['seriesuid'],
                        'patient': patient_name,
                        'subset': item['subset'],
                        **meta
                    }
                }
                torch.save(sample, output_dir / f"sample_{sample_idx:05d}.pt")
                sample_idx += 1
                stats['positive'] += 1
                stats['nodule_sizes'].append(nodule['diameter'])
                
            except Exception:
                stats['skipped'] += 1
                continue
        
        # Negative Samples (Context / Background)
        if include_negatives and len(patient_nodules) > 0:
            n_negatives = int(len(patient_nodules) * negative_ratio)
            
            for _ in range(n_negatives):
                vol_h, vol_w, vol_d = volume.shape
                
                # Random center away from borders
                rand_y = np.random.randint(patch_size[0]//2, vol_h - patch_size[0]//2)
                rand_x = np.random.randint(patch_size[1]//2, vol_w - patch_size[1]//2)
                rand_z = np.random.randint(patch_size[2]//2, vol_d - patch_size[2]//2)
                
                patch = extract_patch(volume, (rand_y, rand_x, rand_z), patch_size, pad_value=HU_MIN)
                patch = preprocess_ct_volume(patch, HU_MIN, HU_MAX)
                
                # Skip if mostly air
                if patch.mean() < 0.1:
                    continue
                
                mask = np.zeros(patch_size, dtype=np.float32)
                sample = {
                    'patch': torch.from_numpy(patch).unsqueeze(0),
                    'mask': torch.from_numpy(mask).unsqueeze(0),
                    'meta': {'is_negative': True}
                }
                
                torch.save(sample, output_dir / f"sample_{sample_idx:05d}.pt")
                sample_idx += 1
                stats['negative'] += 1
    
    # Persist metadata
    cache_meta = {
        'patch_size': patch_size,
        'num_samples': sample_idx,
        'positive_samples': stats['positive'],
        'negative_samples': stats['negative'],
        'subsets': subset_indices
    }
    
    with open(output_dir / "cache_meta.json", 'w') as f:
        json.dump(cache_meta, f, indent=2)


def main():
    print("Pre-processing pipeline started.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    
    print("[1/2] Train Partition")
    generate_cache(TRAIN_SUBSETS, TRAIN_CACHE, include_negatives=True, negative_ratio=0.3)
    
    print("[2/2] Validation Partition")
    generate_cache(VAL_SUBSETS, VAL_CACHE, include_negatives=True, negative_ratio=0.2)
    
    print("Conversion complete.")

if __name__ == "__main__":
    main()
