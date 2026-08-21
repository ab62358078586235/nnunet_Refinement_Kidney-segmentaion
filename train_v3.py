# train_v3.py
# Training on NEW 100-case dataset
# ─────────────────────────────────────────────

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

from models.attention_unet import AttentionUNet
from losses import ComprehensiveLoss

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
CONFIG = {
    "data_dir"          : "D:/nnUNet/refinement_project/dataset_v2",
    "pred_dir"          : "D:/nnUNet/predict_output_v2",
    "runs_dir"          : "D:/nnUNet/refinement_project/runs_v2",
    "epochs"            : 50,
    "lr"                : 1e-3,
    "weight_decay"      : 1e-4,
    "empty_ratio"       : 0.15,
    "min_kidney_voxels" : 10,
    "base_features"     : 16,
    "train_ratio"       : 0.80,
    "test_ratio"        : 0.20,
}

os.makedirs(CONFIG['runs_dir'], exist_ok=True)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_volume(img_path, pred_path, gt_path):
    img  = nib.load(img_path ).get_fdata().astype(np.float32)
    pred = nib.load(pred_path).get_fdata().astype(np.float32)
    gt   = nib.load(gt_path  ).get_fdata().astype(np.float32)
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    img = (img - p1) / (p99 - p1 + 1e-8)
    return img, pred, gt

def augment(img_s, pred_s, gt_s):
    if random.random() > 0.5:
        img_s  = np.fliplr(img_s ).copy()
        pred_s = np.fliplr(pred_s).copy()
        gt_s   = np.fliplr(gt_s  ).copy()
    if random.random() > 0.5:
        img_s  = np.flipud(img_s ).copy()
        pred_s = np.flipud(pred_s).copy()
        gt_s   = np.flipud(gt_s  ).copy()
    angle = random.uniform(-15, 15)
    h, w  = img_s.shape
    M     = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    img_s  = cv2.warpAffine(img_s,  M, (w, h))
    pred_s = cv2.warpAffine(pred_s, M, (w, h))
    gt_s   = cv2.warpAffine(gt_s,   M, (w, h))
    if random.random() > 0.5:
        img_s = img_s * random.uniform(0.85, 1.15)
    if random.random() > 0.6:
        img_s = img_s + np.random.normal(0, 0.03, img_s.shape)
    return img_s, pred_s, gt_s

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
data_dir = CONFIG['data_dir']
pred_dir = CONFIG['pred_dir']

# Check predictions exist
if not os.path.exists(pred_dir):
    print("ERROR: Prediction folder not found!")
    print("Expected: " + pred_dir)
    sys.exit(1)

pred_files = sorted([
    f for f in os.listdir(pred_dir)
    if f.endswith('.nii.gz') and not f.endswith('_0000.nii.gz')
])

print("=" * 60)
print("REFINEMENT MODEL TRAINING v3 — 100 CASES")
print("=" * 60)
print("Predictions found : " + str(len(pred_files)))

if len(pred_files) == 0:
    print("No predictions found!")
    sys.exit(1)

# Split 80/20
n_train     = int(len(pred_files) * CONFIG['train_ratio'])
train_cases = pred_files[:n_train]
test_cases  = pred_files[n_train:]

print("Train cases  : " + str(len(train_cases)))
print("Test cases   : " + str(len(test_cases)))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device       : " + str(device))

# Model
model = AttentionUNet(
    in_channels   = 2,
    base_features = CONFIG['base_features']
).to(device)

params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Parameters   : " + str(params))

optimizer = optim.AdamW(
    model.parameters(),
    lr           = CONFIG['lr'],
    weight_decay = CONFIG['weight_decay']
)
scheduler = CosineAnnealingLR(
    optimizer,
    T_max   = CONFIG['epochs'],
    eta_min = 1e-6
)
criterion = ComprehensiveLoss()

best_loss = float('inf')
history   = {'train_loss': [], 'lr': []}

# Create run directory
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir   = os.path.join(
    CONFIG['runs_dir'],
    "attention_unet_v3_" + timestamp
)
os.makedirs(run_dir, exist_ok=True)

# Save config
with open(os.path.join(run_dir, "config.json"), 'w') as f:
    json.dump(CONFIG, f, indent=2)

# Save test cases for evaluation
with open(os.path.join(run_dir, "test_cases.json"), 'w') as f:
    json.dump(test_cases, f, indent=2)

print()
print("Run dir      : " + run_dir)
print("=" * 60)
print("TRAINING STARTED")
print("=" * 60)

for epoch in range(CONFIG['epochs']):
    model.train()
    total_loss = 0.0
    n_slices   = 0

    for case in train_cases:
        img_path  = os.path.join(data_dir, "images", case)
        pred_path = os.path.join(pred_dir,           case)
        gt_path   = os.path.join(data_dir, "labels", case)

        if not os.path.exists(img_path):
            continue
        if not os.path.exists(gt_path):
            continue
        if not os.path.exists(pred_path):
            continue

        img, pred, gt = load_volume(img_path, pred_path, gt_path)

        for z in range(img.shape[2]):
            img_s  = img [:,:,z]
            pred_s = pred[:,:,z]
            gt_s   = gt  [:,:,z]

            if gt_s.sum() <= CONFIG['min_kidney_voxels']:
                if random.random() > CONFIG['empty_ratio']:
                    continue

            img_s, pred_s, gt_s = augment(img_s, pred_s, gt_s)

            inp   = np.stack([img_s, pred_s], axis=0)
            inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)
            gt_t  = torch.tensor(gt_s).unsqueeze(0).unsqueeze(0).float().to(device)

            out  = model(inp_t)
            loss = criterion(out, gt_t)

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

    print("Epoch [" + str(epoch+1).zfill(3) +
          "/" + str(CONFIG['epochs']) + "]" +
          "  Loss=" + str(round(avg_loss,5)) +
          "  LR=" + str(round(curr_lr,7)) +
          "  Slices=" + str(n_slices))

    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save(
            model.state_dict(),
            os.path.join(run_dir, "best_model.pth")
        )
        print("  >>> Best model saved!")

# Save final model
torch.save(
    model.state_dict(),
    os.path.join(run_dir, "final_model.pth")
)

# Save history
with open(os.path.join(run_dir, "history.json"), 'w') as f:
    json.dump(history, f, indent=2)

print()
print("=" * 60)
print("TRAINING COMPLETE!")
print("=" * 60)
print("Best loss  : " + str(round(best_loss, 5)))
print("Saved to   : " + run_dir)
print()
print("Test cases (" + str(len(test_cases)) + "):")
for c in test_cases:
    print("  " + c)
print()
print("NEXT: Run evaluate_v3.py")