# models/simple_cnn.py
# Original 3-layer CNN - kept for ablation study comparison
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    Original 3-layer CNN baseline.
    Kept for ablation study comparison.
    Input:  2 channels (MRI + nnUNet prediction)
    Output: 1 channel logit
    """
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 1, 1)
        )

    def forward(self, x):
        return self.conv(x)


# ─────────────────────────────────────────────────────────────
# Test
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing SimpleCNN...")
    model  = SimpleCNN()
    x      = torch.randn(1, 2, 256, 256)
    out    = model(x)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Input  shape : {x.shape}")
    print(f"  Output shape : {out.shape}")
    print(f"  Parameters   : {params:,}")
    print("SimpleCNN working correctly!")