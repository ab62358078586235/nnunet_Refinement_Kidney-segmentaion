# train_v2.py — Master Thesis Quality Training
# ─────────────────────────────────────────────────────────────

import os
import sys
import json
import random
import numpy as np
import nibabel as nib
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import cv2
from datetime import datetime

# Import our modules
from models.attention_unet import AttentionUNet
from losses import ComprehensiveLoss

# ─────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "data_dir"          : "D:/nnUNet/refinement_project/dataset",
    "runs_dir"          : "D:/nnUNet/refinement_project/runs",
    "epochs"            : 50,
    "lr"                : 1e-3,
    "weight_decay"      : 1e-4,
    "empty_ratio"       : 0.15,
    "min_kidney_voxels" : 10,
    "base_features"     : 16,
}

# ─────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────
def load_volume(img_path, pred_path, gt_path):
    """
    Load one case (3D volumes).
    Uses percentile normalization — better than mean/std for MRI.
    """
    img  = nib.load(img_path ).get_fdata().astype(np.float32)
    pred = nib.load(pred_path).get_fdata().astype(np.float32)
    gt   = nib.load(gt_path  ).get_fdata().astype(np.float32)

    # Percentile normalization (handles MRI outlier intensities)
    p1,  p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    img = (img - p1) / (p99 - p1 + 1e-8)

    return img, pred, gt

# ─────────────────────────────────────────────────────────────
# AUGMENTATION
# ─────────────────────────────────────────────────────────────
def augment_slice(img_s, pred_s, gt_s):
    """
    Apply random augmentations to a 2D slice.
    Same transform applied to img, pred, AND gt.
    """
    # 1. Horizontal flip
    if random.random() > 0.5:
        img_s  = np.fliplr(img_s ).copy()
        pred_s = np.fliplr(pred_s).copy()
        gt_s   = np.fliplr(gt_s  ).copy()

    # 2. Vertical flip
    if random.random() > 0.5:
        img_s  = np.flipud(img_s ).copy()
        pred_s = np.flipud(pred_s).copy()
        gt_s   = np.flipud(gt_s  ).copy()

    # 3. Rotation
    angle = random.uniform(-15, 15)
    h, w  = img_s.shape
    M     = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    img_s  = cv2.warpAffine(img_s,  M, (w, h))
    pred_s = cv2.warpAffine(pred_s, M, (w, h))
    gt_s   = cv2.warpAffine(gt_s,   M, (w, h))

    # 4. Intensity jitter (MRI-specific)
    if random.random() > 0.5:
        img_s = img_s * random.uniform(0.85, 1.15)

    # 5. Gaussian noise (MRI-specific)
    if random.random() > 0.6:
        img_s = img_s + np.random.normal(0, 0.03, img_s.shape)

    return img_s, pred_s, gt_s

# ─────────────────────────────────────────────────────────────
# TRAINING FUNCTION
# ─────────────────────────────────────────────────────────────
def train(train_cases, config, run_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice       : {device}")
    print(f"Train cases  : {train_cases}")
    print(f"Run dir      : {run_dir}\n")

    # Model
    model = AttentionUNet(
        in_channels   = 2,
        base_features = config['base_features']
    ).to(device)

    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model        : AttentionUNet")
    print(f"Parameters   : {params:,}")
    print(f"Epochs       : {config['epochs']}")
    print(f"LR           : {config['lr']}\n")

    # Optimizer + Scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr           = config['lr'],
        weight_decay = config['weight_decay']
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max   = config['epochs'],
        eta_min = 1e-6
    )
    criterion = ComprehensiveLoss()

    best_loss = float('inf')
    history   = {'train_loss': [], 'lr': []}

    print("=" * 60)
    print("TRAINING STARTED")
    print("=" * 60)

    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0.0
        n_slices   = 0

        for case in train_cases:
            data_dir = config['data_dir']

            img, pred, gt = load_volume(
                os.path.join(data_dir, "images", case),
                os.path.join(data_dir, "preds",  case),
                os.path.join(data_dir, "labels", case),
            )

            D = img.shape[2]

            for z in range(D):
                img_s  = img [:, :, z]
                pred_s = pred[:, :, z]
                gt_s   = gt  [:, :, z]

                # Smart sampling: balance kidney vs background
                has_kidney = gt_s.sum() > config['min_kidney_voxels']
                if not has_kidney:
                    if random.random() > config['empty_ratio']:
                        continue

                # Augmentation
                img_s, pred_s, gt_s = augment_slice(img_s, pred_s, gt_s)

                # Build input tensor: (1, 2, H, W)
                inp   = np.stack([img_s, pred_s], axis=0)
                inp_t = torch.tensor(inp  ).unsqueeze(0).float().to(device)
                gt_t  = torch.tensor(gt_s ).unsqueeze(0).unsqueeze(0).float().to(device)

                # Forward + backward
                output = model(inp_t)
                loss   = criterion(output, gt_t)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                total_loss += loss.item()
                n_slices   += 1

        scheduler.step()
        avg_loss = total_loss / max(n_slices, 1)
        curr_lr  = scheduler.get_last_lr()[0]

        history['train_loss'].append(avg_loss)
        history['lr'].append(curr_lr)

        # Print every epoch
        print(f"Epoch [{epoch+1:3d}/{config['epochs']}]  "
              f"Loss: {avg_loss:.5f}  "
              f"LR: {curr_lr:.7f}  "
              f"Slices: {n_slices}")

        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                model.state_dict(),
                os.path.join(run_dir, "best_model.pth")
            )
            print(f"  >>> Best model saved (loss={best_loss:.5f})")

    # Save final model
    torch.save(
        model.state_dict(),
        os.path.join(run_dir, "final_model.pth")
    )

    # Save history
    with open(os.path.join(run_dir, "history.json"), 'w') as f:
        json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print(f"TRAINING COMPLETE")
    print(f"Best loss  : {best_loss:.5f}")
    print(f"Saved to   : {run_dir}")
    print("=" * 60)

    return model, history

# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    data_dir = CONFIG['data_dir']
    cases    = sorted(os.listdir(os.path.join(data_dir, "images")))

    train_cases = cases[:7]
    test_cases  = cases[7:]

    print("=" * 60)
    print("REFINEMENT MODEL — TRAINING v2")
    print("=" * 60)
    print(f"All cases    : {cases}")
    print(f"Train cases  : {train_cases}")
    print(f"Test cases   : {test_cases}")

    # Create timestamped run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir   = os.path.join(
        CONFIG['runs_dir'],
        f"attention_unet_{timestamp}"
    )
    os.makedirs(run_dir, exist_ok=True)

    # Save config for reproducibility
    with open(os.path.join(run_dir, "config.json"), 'w') as f:
        json.dump(CONFIG, f, indent=2)

    # Train
    model, history = train(train_cases, CONFIG, run_dir)