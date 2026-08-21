# models/unet2d.py
# Standard 2D U-Net for segmentation refinement
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """
    Two consecutive: Conv → BatchNorm → ReLU
    Foundation block of U-Net.
    """
    def __init__(self, in_ch, out_ch, dropout_p=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(out_ch, out_ch, kernel_size=3,
                      padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Downsampling: MaxPool2d → DoubleConv"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch)
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    """
    Upsampling: ConvTranspose2d → concat skip → DoubleConv
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up   = nn.ConvTranspose2d(
            in_ch, in_ch // 2,
            kernel_size=2, stride=2
        )
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x  = self.up(x)
        # Pad to match skip connection size
        dY = skip.size(2) - x.size(2)
        dX = skip.size(3) - x.size(3)
        x  = F.pad(x, [dX // 2, dX - dX // 2,
                        dY // 2, dY - dY // 2])
        x  = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet2D(nn.Module):
    """
    Full 2D U-Net for segmentation refinement.
    Input:  2 channels (MRI slice + nnUNet prediction slice)
    Output: 1 channel logit map
    """
    def __init__(self, in_channels=2, base_features=32):
        super().__init__()
        f = base_features   # 32

        # Encoder
        self.inc   = DoubleConv(in_channels, f)      # → 32
        self.down1 = Down(f,     f * 2)              # → 64
        self.down2 = Down(f * 2, f * 4)              # → 128
        self.down3 = Down(f * 4, f * 8)              # → 256

        # Bottleneck
        self.bottle = DoubleConv(f * 8, f * 16)      # → 512

        # Decoder
        self.up1 = Up(f * 16, f * 8)
        self.up2 = Up(f * 8,  f * 4)
        self.up3 = Up(f * 4,  f * 2)
        self.up4 = Up(f * 2,  f)

        # Output
        self.outc = nn.Conv2d(f, 1, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottle(x4)
        # Decoder
        x  = self.up1(x5, x4)
        x  = self.up2(x,  x3)
        x  = self.up3(x,  x2)
        x  = self.up4(x,  x1)
        return self.outc(x)


# ─────────────────────────────────────────────────────────────
# Test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing UNet2D...")
    model  = UNet2D(in_channels=2, base_features=32)
    x      = torch.randn(1, 2, 256, 256)
    out    = model(x)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Input  shape : {x.shape}")
    print(f"  Output shape : {out.shape}")
    print(f"  Parameters   : {params:,}")
    print("UNet2D working correctly!")