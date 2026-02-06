"""
CT Preprocessing Utilities
--------------------------
Handles the conversion of raw DICOM/MHD values into model-ready tensors.

Key Operations:
1. Windowing: Clamps Hounsfield Units (HU) to the lung intensity range.
2. Normalization: Scales values to [0, 1].
3. Patch Extraction: Handles boundary conditions when extracting 3D sub-volumes.

Design Decision:
We use a fixed window of [-1000, 400] HU.
- -1000 HU approx Air
- +400 HU covers dense nodules and soft tissue
High density structures (bone/metal) are clamped to 400 to prevent outlier gradients.
"""

import numpy as np
from typing import Tuple, Optional


def apply_hu_windowing(
    volume: np.ndarray,
    hu_min: float = -1000,
    hu_max: float = 400
) -> np.ndarray:
    """
    Clips CT values to a specific Hounsfield Unit range.
    Values outside this range are not relevant for lung nodule detection.
    """
    return np.clip(volume, hu_min, hu_max)


def normalize_to_unit(
    volume: np.ndarray,
    hu_min: float = -1000,
    hu_max: float = 400
) -> np.ndarray:
    """
    Linear normalization to [0, 1].
    Assumes volume is already windowed or values are within expected range.
    """
    normalized = (volume - hu_min) / (hu_max - hu_min)
    return normalized.astype(np.float32)


def preprocess_ct_volume(
    volume: np.ndarray,
    hu_min: float = -1000,
    hu_max: float = 400
) -> np.ndarray:
    """
    Full preprocessing pipeline: Windowing -> Normalization.
    """
    windowed = apply_hu_windowing(volume, hu_min, hu_max)
    normalized = normalize_to_unit(windowed, hu_min, hu_max)
    return normalized


def extract_patch(
    volume: np.ndarray,
    center: Tuple[int, int, int],
    patch_size: Tuple[int, int, int],
    pad_value: float = 0.0
) -> np.ndarray:
    """
    Extracts a 3D patch from the volume with boundary padding.
    
    Handles edge cases where the requested center is too close to the volume border.
    In such cases, the output is padded with `pad_value` (default: 0.0/Air)
    to maintain consistent output shape.
    
    Args:
        volume: Source 3D array
        center: (y, x, z) coordinate
        patch_size: (h, w, d) output dimensions
    """
    y, x, z = center
    h, w, d = patch_size
    
    vol_h, vol_w, vol_d = volume.shape
    
    # Calculate crop coordinates
    y_start = y - h // 2
    x_start = x - w // 2
    z_start = z - d // 2
    
    y_end = y_start + h
    x_end = x_start + w
    z_end = z_start + d
    
    # Calculate padding requirements
    pad_y_before = max(0, -y_start)
    pad_x_before = max(0, -x_start)
    pad_z_before = max(0, -z_start)
    
    pad_y_after = max(0, y_end - vol_h)
    pad_x_after = max(0, x_end - vol_w)
    pad_z_after = max(0, z_end - vol_d)
    
    # Clamp coordinates to valid volume range
    y_start_clamped = max(0, y_start)
    x_start_clamped = max(0, x_start)
    z_start_clamped = max(0, z_start)
    
    y_end_clamped = min(vol_h, y_end)
    x_end_clamped = min(vol_w, x_end)
    z_end_clamped = min(vol_d, z_end)
    
    # Extract valid region
    extracted = volume[
        y_start_clamped:y_end_clamped,
        x_start_clamped:x_end_clamped,
        z_start_clamped:z_end_clamped
    ]
    
    # Apply padding if necessary
    if any([pad_y_before, pad_x_before, pad_z_before,
            pad_y_after, pad_x_after, pad_z_after]):
        patch = np.full(patch_size, pad_value, dtype=volume.dtype)
        
        # Place extracted data into the center of the padded array
        patch[
            pad_y_before:h - pad_y_after,
            pad_x_before:w - pad_x_after,
            pad_z_before:d - pad_z_after
        ] = extracted
        return patch
    
    return extracted


def create_spherical_mask(
    shape: Tuple[int, int, int],
    center: Tuple[float, float, float],
    radius: float,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> np.ndarray:
    """
    Generates a binary spherical mask.
    
    Used to rasterize the LUNA16 annotation (center + diameter) into a 
    voxel grid for training. Accurate spacing handling is critical as CT scans
    are anisotropic (z-spacing != x/y-spacing).
    """
    h, w, d = shape
    cy, cx, cz = center
    sy, sx, sz = spacing
    
    # Vectorized grid generation
    y = np.arange(h)
    x = np.arange(w)
    z = np.arange(d)
    
    yy, xx, zz = np.meshgrid(y, x, z, indexing='ij')
    
    # Ellipsoid equation accounting for pixel spacing
    dist = np.sqrt(
        ((yy - cy) * sy) ** 2 +
        ((xx - cx) * sx) ** 2 +
        ((zz - cz) * sz) ** 2
    )
    
    mask = (dist <= radius).astype(np.float32)
    return mask
