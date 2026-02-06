"""
Visualize Model Predictions
---------------------------
Generates side-by-side comparisons:
CT Slice | Ground Truth | Prediction | Overlay

Helps to visually verify if the model is accurate.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from tqdm import tqdm

from config import CHECKPOINT_DIR
from dataset import get_cached_datasets
from model import create_model

OUTPUT_DIR = Path("ml/outputs/visualizations")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def visualize_sample(model, dataset, index, device, threshold=0.95):
    patch, mask = dataset[index]
    
    # Predict
    input_tensor = patch.unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        prob = output.cpu().numpy()[0, 0]
    
    # Get middle slice for visualization
    mid_z = patch.shape[-1] // 2
    
    img_slice = patch[0, :, :, mid_z].numpy()
    mask_slice = mask[0, :, :, mid_z].numpy()
    pred_slice = prob[:, :, mid_z]
    pred_binary = (pred_slice > threshold).astype(float)
    
    # Plot
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    # 1. Input CT
    axes[0].imshow(img_slice, cmap='gray')
    axes[0].set_title(f"CT Input (z={mid_z})")
    
    # 2. Ground Truth
    axes[1].imshow(img_slice, cmap='gray')
    axes[1].imshow(mask_slice, cmap='Reds', alpha=0.5 if mask_slice.max() > 0 else 0)
    axes[1].set_title("Ground Truth")
    
    # 3. Prediction (Prob)
    axes[2].imshow(pred_slice, cmap='jet', vmin=0, vmax=1)
    axes[2].set_title("Prediction Heatmap")
    
    # 4. Overlay
    axes[3].imshow(img_slice, cmap='gray')
    axes[3].imshow(pred_binary, cmap='Greens', alpha=0.5 if pred_binary.max() > 0 else 0)
    axes[3].set_title(f"Result (Thresh={threshold})")
    
    # Save
    save_path = OUTPUT_DIR / f"sample_{index}.png"
    plt.savefig(save_path)
    plt.close()
    return save_path

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = CHECKPOINT_DIR / "best_model.pt"
    
    print("Loading model...")
    model = create_model()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    train_ds, val_ds = get_cached_datasets()
    
    print("Generating visualizations...")
    # Visualize 5 positives and 3 negatives
    indices = [0, 10, 20, 30, 40] # Likely positives
    
    # Find some negatives (empty masks)
    neg_indices = []
    for i in range(len(val_ds)):
        _, mask = val_ds[i]
        if mask.max() == 0:
            neg_indices.append(i)
            if len(neg_indices) >= 3: break
            
    all_indices = indices + neg_indices
    
    for idx in tqdm(all_indices):
        save_path = visualize_sample(model, val_ds, idx, device)
        
    print(f"Saved {len(all_indices)} images to {OUTPUT_DIR}")
