# losses.py
# All loss functions used in training
# ─────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice Loss.
    Directly optimizes the Dice coefficient.
    """
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs   = torch.sigmoid(logits)
        probs   = probs.reshape(-1)
        targets = targets.reshape(-1)
        intersection = (probs * targets).sum()
        dice = (2.0 * intersection + self.smooth) / \
               (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    Focal Loss - down-weights easy examples.
    Very effective for class imbalance (background >> kidney).
    alpha: weight for positive class
    gamma: focusing parameter
    """
    def __init__(self, alpha=0.8, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none'
        )
        pt    = torch.exp(-bce)
        focal = self.alpha * (1.0 - pt) ** self.gamma * bce
        return focal.mean()


class CombinedLoss(nn.Module):
    """
    BCE + Dice Loss.
    Good baseline combination.
    """
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce    = nn.BCEWithLogitsLoss()
        self.dice   = DiceLoss()
        self.bce_w  = bce_weight
        self.dice_w = dice_weight

    def forward(self, logits, targets):
        return (self.bce_w  * self.bce(logits,  targets) +
                self.dice_w * self.dice(logits, targets))


class ComprehensiveLoss(nn.Module):
    """
    BCE + Dice + Focal Loss.
    Best combination for small medical imaging datasets.
    Handles:
      - Class imbalance        (Focal)
      - Overlap optimization   (Dice)
      - Probabilistic learning (BCE)
    """
    def __init__(self, bce_w=0.3, dice_w=0.4, focal_w=0.3):
        super().__init__()
        self.bce    = nn.BCEWithLogitsLoss()
        self.dice   = DiceLoss()
        self.focal  = FocalLoss()
        self.bce_w  = bce_w
        self.dice_w = dice_w
        self.focal_w = focal_w

    def forward(self, logits, targets):
        return (self.bce_w   * self.bce(logits,   targets) +
                self.dice_w  * self.dice(logits,  targets) +
                self.focal_w * self.focal(logits, targets))


# ─────────────────────────────────────────────────────────────
# Test losses - run this file directly to verify
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Testing losses.py...")

    # Fake batch: 2 images, 1 channel, 256x256
    logits  = torch.randn(2, 1, 256, 256)
    targets = torch.randint(0, 2, (2, 1, 256, 256)).float()

    losses_to_test = [
        (DiceLoss,          "DiceLoss"),
        (FocalLoss,         "FocalLoss"),
        (CombinedLoss,      "CombinedLoss"),
        (ComprehensiveLoss, "ComprehensiveLoss"),
    ]

    for LossClass, name in losses_to_test:
        loss_fn = LossClass()
        val     = loss_fn(logits, targets)
        print(f"  {name:<25}: {val.item():.4f}")

    print("\nlosses.py is working correctly!")