# models/attention_unet.py
# Attention U-Net for kidney segmentation refinement
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from models.unet2d import DoubleConv, Down
except ImportError:
    from unet2d import DoubleConv, Down


class AttentionGate(nn.Module):
    """
    Attention Gate (Oktay et al., 2018).
    Learns to focus on relevant spatial regions (kidneys).
    Suppresses irrelevant background activations.

    g = gating signal from deeper layer (coarse features)
    x = skip connection from encoder    (fine features)
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g,  F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l,  F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1,    kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        # Align spatial dimensions if needed
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(
                g1, size=x1.shape[2:],
                mode='bilinear',
                align_corners=False
            )
        # Compute attention map (alpha)
        alpha = self.psi(self.relu(g1 + x1))
        # Apply attention to skip connection
        return x * alpha


class AttentionUp(nn.Module):
    """
    Upsampling block with attention gate on skip connection.
    """
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(
            in_ch, in_ch // 2,
            kernel_size=2, stride=2
        )
        self.attn = AttentionGate(
            F_g   = in_ch // 2,
            F_l   = skip_ch,
            F_int = skip_ch // 2
        )
        self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)

    def forward(self, x, skip):
        x    = self.up(x)
        skip = self.attn(g=x, x=skip)
        # Pad to match sizes
        dY = skip.size(2) - x.size(2)
        dX = skip.size(3) - x.size(3)
        x  = F.pad(x, [dX // 2, dX - dX // 2,
                        dY // 2, dY - dY // 2])
        x  = torch.cat([skip, x], dim=1)
        return self.conv(x)


class AttentionUNet(nn.Module):
    """
    Attention U-Net for kidney segmentation refinement.

    Advantages over plain U-Net:
    ✓ Attention gates focus on kidney boundary regions
    ✓ Suppresses irrelevant background
    ✓ Works well on small datasets
    ✓ Attention maps are visualizable (interpretable)

    Input:  2 channels (MRI + nnUNet prediction)
    Output: 1 channel logit
    """
    def __init__(self, in_channels=2, base_features=32):
        super().__init__()
        f = base_features  # 32

        # Encoder
        self.inc    = DoubleConv(in_channels, f)     # → 32
        self.down1  = Down(f,     f * 2)             # → 64
        self.down2  = Down(f * 2, f * 4)             # → 128
        self.down3  = Down(f * 4, f * 8)             # → 256

        # Bottleneck
        self.bottle = DoubleConv(f * 8, f * 16)      # → 512

        # Decoder with attention gates
        self.up1 = AttentionUp(f * 16, f * 8,  f * 8)
        self.up2 = AttentionUp(f * 8,  f * 4,  f * 4)
        self.up3 = AttentionUp(f * 4,  f * 2,  f * 2)
        self.up4 = AttentionUp(f * 2,  f,      f)

        # Output
        self.outc = nn.Conv2d(f, 1, kernel_size=1)

        # Initialize weights properly
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode='fan_out',
                    nonlinearity='relu'
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)

    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottle(x4)
        # Decoder path with attention
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        return self.outc(x)


# ─────────────────────────────────────────────────────────────
# Test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing AttentionUNet...")
    model  = AttentionUNet(in_channels=2, base_features=16)
    x      = torch.randn(1, 2, 256, 256)
    out    = model(x)
    params = sum(p.numel() for p in model.parameters()
                 if p.requires_grad)
    print(f"  Input  shape : {x.shape}")
    print(f"  Output shape : {out.shape}")
    print(f"  Parameters   : {params:,}")
    print("AttentionUNet working correctly!")