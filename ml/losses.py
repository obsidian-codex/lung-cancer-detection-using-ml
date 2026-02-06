"""
Loss Functions
--------------
We combine Dice Loss and Focal Loss. 

Rationale:
1. Dice Loss: Handles the gross class imbalance (nodules are <0.1% of the volume). 
   It optimizes the overlap directly, which is what we actually care about.
2. Focal Loss: Forces the model to focus on "hard" examples (boundaries, small nodules). 
   Standard Cross Entropy gets lazy and just predicts background everywhere.

Formula: Loss = Dice_Weight * Dice + Focal_Weight * Focal
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import DICE_WEIGHT, FOCAL_WEIGHT, FOCAL_GAMMA


class DiceLoss(nn.Module):
    """
    Computes Semantic Dice Loss.
    
    Ref: V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation
    
    We use a smooth factor of 1e-6 to avoid DivisionByZero when a patch is empty.
    """
    
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Flatten spatial dims: (B, 1, H, W, D) -> (B, N)
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        
        # We use the squared sum definition in some papers, but simple sum works better here.
        pred_sum = pred_flat.sum(dim=1)
        target_sum = target_flat.sum(dim=1)
        
        dice = (2.0 * intersection + self.smooth) / (pred_sum + target_sum + self.smooth)
        
        return (1.0 - dice).mean()


class FocalLoss(nn.Module):
    """
    Focal Loss (Lin et al.)
    
    Weighted modification of Cross Entropy that penalizes hard-to-classify examples.
    
    gamma=2.0 reduces the loss contribution of easy examples (background).
    alpha=0.25 balances positive/negative class importance.
    """
    
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Clamp predictors to prevent log(0)
        eps = 1e-7
        pred = torch.clamp(pred, min=eps, max=1-eps)
        
        # Standard BCE
        bce = -(target * torch.log(pred) + (1 - target) * torch.log(1 - pred))
        
        # Weighting
        pos_weight = self.alpha
        neg_weight = 1 - self.alpha
        
        weight = pos_weight * target + neg_weight * (1 - target)
        
        # Focusing parameter
        # If target=1, pt=pred. If target=0, pt=1-pred.
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_term = (1 - pt) ** self.gamma
        
        loss = weight * focal_term * bce
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    The composite objective function.
    
    We found that:
    - Pure Dice leads to unstable gradients early in training.
    - Pure Focal converges slowly on shape details.
    - Combined is the sweet spot.
    """
    
    def __init__(
        self,
        dice_weight: float = DICE_WEIGHT,
        focal_weight: float = FOCAL_WEIGHT,
        focal_gamma: float = FOCAL_GAMMA
    ):
        super().__init__()
        
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(gamma=focal_gamma)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple:
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        
        total = self.dice_weight * dice + self.focal_weight * focal
        
        return total, dice, focal


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """
    Evaluation Metric (Not Differentiable).
    Hard-thresholds predictions to report actual overlap.
    """
    pred_binary = (pred > threshold).float()
    
    pred_flat = pred_binary.view(-1)
    target_flat = target.view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum()
    
    if union == 0:
        return torch.tensor(1.0)  # Perfect match (both empty)
    
    return (2.0 * intersection) / union

