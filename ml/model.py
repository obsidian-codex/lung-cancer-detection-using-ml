"""
3D U-Net Architecture
---------------------
This is the workhorse of the Stage-1 Screening system.

Design Constraints:
1. GPU VRAM (8GB): This is the hard limit. It dictates why we only have 4 levels 
   and why we start with 32 filters instead of 64.
2. 3D Context: Nodule detection requires Z-axis info, so 2D slices were non-starters.
   We use (64x64x32) patches.

Why InstanceNorm?
We trained with effectively Batch Size = 2 (due to memory). 
Batch Normalization statistics are garbage at that size. 
Instance Normalization computes stats per-sample, which is stable for small batches.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from config import MODEL_CONFIG
except ImportError:
    from ml.config import MODEL_CONFIG

class ConvBlock3D(nn.Module):
    """
    Standard building block: Conv3D -> InstanceNorm -> LeakyReLU.
    
    We use InstanceNorm because Batch Size is often 1 or 2 during inference/training.
    BatchNorm would introduce massive variance here.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # Checkpoint lacks bias for these convs (likely due to following InstanceNorm)
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm = nn.InstanceNorm3d(out_channels, affine=True)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class DoubleConv3D(nn.Module):
    """
    Two ConvBlocks in a row. 
    Used in the Decoder to refine features after concatenation.
    """
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.conv1 = ConvBlock3D(in_channels, out_channels)
        self.conv2 = ConvBlock3D(out_channels, out_channels)
        self.dropout = nn.Dropout3d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        x = self.conv1(x)
        x = self.dropout(x)
        x = self.conv2(x)
        return x


class EncoderBlock(nn.Module):
    """
    Downsampling path.
    We use MaxPool3D(2) to halve the spatial dimensions.
    """
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        # Checkpoint expects 'conv' attribute containing the double conv
        self.conv = DoubleConv3D(in_channels, out_channels, dropout)
        self.pool = nn.MaxPool3d(2)

    def forward(self, x):
        x = self.conv(x)
        p = self.pool(x)
        return x, p


class DecoderBlock(nn.Module):
    """
    Upsampling Block.
    1. Expands low-res features (Transposed Conv).
    2. Concatenates with stored high-res features from Encoder.
    3. Refines the combined features.
    
    This is where the magic (skip connections) happens, allowing the model
    to see both "Wait, that looks like a lung" (low res) and 
    "The edge is exactly at pixel 42" (high res).
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.0
    ):
        super().__init__()
        
        # Learnable upsampling. Could use interpolation, but we are fancy.
        self.up = nn.ConvTranspose3d(
            in_channels, out_channels,
            kernel_size=2, stride=2
        )
        
        # We concat "up" output + "skip" connection, so input doubles
        self.conv = DoubleConv3D(out_channels * 2, out_channels, dropout)
    
    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        
        # Sometimes MaxPool rounds dimensions in weird ways, causing mismatch.
        # This fixes it by forcing x to match skip's size.
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode='trilinear', align_corners=False)
        
        # Concatenate along channel axis (Batch, Channel, D, H, W)
        # dim=1 is Channel
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class UNet3D(nn.Module):
    """
    The main event. 
    Standard 3D U-Net implementation.
    
    Structure:
    - 4 Encoder levels (Downsampling)
    - 1 Bottleneck (Latent representation)
    - 4 Decoder levels (Upsampling + Skip connections)
    """
    
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_filters: int = 32,
        num_levels: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.num_levels = num_levels
        
        # --- ENCODER PATH ---
        self.encoders = nn.ModuleList()
        enc_in = in_channels
        enc_out = base_filters
        
        # Construct dynamic levels
        for level in range(num_levels - 1):
            self.encoders.append(
                EncoderBlock(enc_in, enc_out, dropout if level > 0 else 0)
            )
            enc_in = enc_out
            enc_out = min(enc_out * 2, 256)  # Cap filters to prevent OOM
        
        # --- BOTTLENECK ---
        self.bottleneck = DoubleConv3D(enc_in, enc_out, dropout)
        
        # --- DECODER PATH ---
        self.decoders = nn.ModuleList()
        dec_in = enc_out
        
        for level in range(num_levels - 2, -1, -1):
            # We are going back up the U-shape
            dec_out = base_filters * (2 ** level)
            self.decoders.append(
                DecoderBlock(dec_in, dec_out, dropout if level > 0 else 0)
            )
            dec_in = dec_out
        
        # --- FINAL OUTPUT ---
        # 1x1 convolution to squash features to a probability map
        self.out_conv = nn.Conv3d(base_filters, out_channels, kernel_size=1)
        
        self._init_weights()
    
    def _init_weights(self):
        """
        Kaiming He initialization. 
        Because random weights are bad, but carefully chosen random weights are good.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv3d) or isinstance(m, nn.ConvTranspose3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Down (Encoder)
        skips = []
        for encoder in self.encoders:
            skip, x = encoder(x)
            skips.append(skip)
        
        # 2. Bottom (Bottleneck)
        x = self.bottleneck(x)
        
        # 3. Up (Decoder)
        # Reverse the skips list so we consume the last one first
        for decoder, skip in zip(self.decoders, reversed(skips)):
            x = decoder(x, skip)
        
        # 4. Final Prediction
        x = self.out_conv(x)
        x = torch.sigmoid(x)  # Squash to [0, 1] probability
        
        return x
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(config: dict = MODEL_CONFIG) -> UNet3D:
    return UNet3D(
        in_channels=config['in_channels'],
        out_channels=config['out_channels'],
        base_filters=config['base_filters'],
        num_levels=config['num_levels'],
        dropout=config['dropout']
    )


if __name__ == "__main__":
    # Sanity check
    print("Building model...")
    model = create_model()
    
    print(f"Stats: {model.count_parameters():,} parameters.")
    print("If this number is > 100M, you're not running this on a laptop.")
    
    # Fake input batch
    x = torch.randn(2, 1, 64, 64, 32)
    print(f"Testing forward pass with input {x.shape}...")
    
    with torch.no_grad():
        out = model(x)
        
    print(f"Output shape: {out.shape} - Success!")
