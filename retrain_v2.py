# =============================================================================
# retrain_v2.py
# Retraining on FIXED labels — 5-fold cross validation
# Run: python retrain_v2.py
# =============================================================================

import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import glob
from sklearn.model_selection import KFold
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import random
from scipy.ndimage import (rotate, zoom, gaussian_filter,
                           map_coordinates, binary_dilation)

# ---- Paths ------------------------------------------------------------------
BASE_DIR     = r"D:\nnUNet\refinement_project"
IMAGE_DIR    = os.path.join(BASE_DIR, "dataset_v2", "images")
LABEL_DIR    = os.path.join(BASE_DIR, "dataset_v2", "labels_fixed")   # FIXED labels
PRED_DIR     = r"D:\nnUNet\predict_output_v2"
RUNS_DIR     = os.path.join(BASE_DIR, "runs_v2")   # new output folder
LOG_FILE     = os.path.join(RUNS_DIR, "training_log.txt")

os.makedirs(RUNS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

from models.attention_unet import AttentionUNet

# ---- Hyperparameters --------------------------------------------------------
NUM_FOLDS    = 5
NUM_EPOCHS   = 200
BATCH_SIZE   = 4
LR           = 1e-3
BASE_FEAT    = 32
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_EVERY   = 25    # save checkpoint every N epochs

print(f"Device: {DEVICE}")
print(f"Label dir: {LABEL_DIR}")
print(f"Output dir: {RUNS_DIR}")

# =============================================================================
# LOSSES
# =============================================================================

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        probs  = torch.sigmoid(logits)
        flat_p = probs.view(-1)
        flat_t = targets.view(-1)
        inter  = (flat_p * flat_t).sum()
        return 1.0 - (2.0 * inter + self.smooth) / \
               (flat_p.sum() + flat_t.sum() + self.smooth)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce   = nn.functional.binary_cross_entropy_with_logits(
                    logits, targets, reduction='none')
        probs = torch.sigmoid(logits)
        pt    = torch.where(targets == 1, probs, 1 - probs)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class ComprehensiveLoss(nn.Module):
    def __init__(self, bce_w=0.3, dice_w=0.4, focal_w=0.3):
        super().__init__()
        self.bce   = nn.BCEWithLogitsLoss()
        self.dice  = DiceLoss()
        self.focal = FocalLoss()
        self.bce_w, self.dice_w, self.focal_w = bce_w, dice_w, focal_w

    def forward(self, logits, targets):
        return (self.bce_w   * self.bce(logits, targets) +
                self.dice_w  * self.dice(logits, targets) +
                self.focal_w * self.focal(logits, targets))

# =============================================================================
# AUGMENTATION
# =============================================================================

def augment_slice(mri, pred, label):
    """Apply random augmentation to a single 2D slice."""

    # Stack for joint transforms
    combined = np.stack([mri, pred, label], axis=0)  # (3, H, W)

    # 1. Random horizontal flip
    if random.random() > 0.5:
        combined = combined[:, :, ::-1].copy()

    # 2. Random vertical flip
    if random.random() > 0.5:
        combined = combined[:, ::-1, :].copy()

    # 3. Random rotation ±15°
    if random.random() > 0.5:
        angle = random.uniform(-15, 15)
        combined[0] = rotate(combined[0], angle, reshape=False, order=1)
        combined[1] = rotate(combined[1], angle, reshape=False, order=0)
        combined[2] = rotate(combined[2], angle, reshape=False, order=0)

    # 4. Random zoom 0.85–1.15
    if random.random() > 0.5:
        factor = random.uniform(0.85, 1.15)
        h, w   = combined.shape[1:]
        zoomed = zoom(combined, [1, factor, factor], order=1)
        # Crop or pad back to original size
        zh, zw = zoomed.shape[1], zoomed.shape[2]
        if factor >= 1.0:
            sh = (zh - h) // 2
            sw = (zw - w) // 2
            combined = zoomed[:, sh:sh+h, sw:sw+w]
        else:
            ph = (h - zh) // 2
            pw = (w - zw) // 2
            pad = np.zeros((3, h, w), dtype=combined.dtype)
            pad[:, ph:ph+zh, pw:pw+zw] = zoomed
            combined = pad

    # Separate back
    mri_out  = combined[0]
    pred_out = (combined[1] > 0.5).astype(np.float32)
    lbl_out  = (combined[2] > 0.5).astype(np.float32)

    # 5. Intensity augmentation on MRI only
    if random.random() > 0.5:
        mri_out = mri_out * random.uniform(0.8, 1.2)
    if random.random() > 0.5:
        mri_out = mri_out + random.uniform(-0.1, 0.1)
    if random.random() > 0.3:
        mri_out = gaussian_filter(mri_out, sigma=random.uniform(0, 1.0))
    if random.random() > 0.5:
        noise = np.random.normal(0, random.uniform(0, 0.05),
                                 mri_out.shape).astype(np.float32)
        mri_out = mri_out + noise

    mri_out = np.clip(mri_out, 0.0, 1.0)
    return mri_out, pred_out, lbl_out

# =============================================================================
# DATASET
# =============================================================================

class KidneySliceDataset(Dataset):
    def __init__(self, case_names, augment=True):
        self.augment = augment
        self.slices  = []   # list of (mri_slice, pred_slice, label_slice)

        missing_pred  = 0
        missing_label = 0

        for name in case_names:
            img_p   = os.path.join(IMAGE_DIR, f"{name}.nii.gz")
            pred_p  = os.path.join(PRED_DIR,  f"{name}.nii.gz")
            label_p = os.path.join(LABEL_DIR, f"{name}.nii.gz")

            if not os.path.isfile(img_p):
                continue
            if not os.path.isfile(pred_p):
                missing_pred += 1
                continue
            if not os.path.isfile(label_p):
                missing_label += 1
                continue

            img_data   = np.asarray(nib.load(img_p).dataobj).astype(np.float32)
            pred_data  = np.asarray(nib.load(pred_p).dataobj).astype(np.float32)
            label_data = np.asarray(nib.load(label_p).dataobj).astype(np.float32)

            # Normalize image
            vmin, vmax = img_data.min(), img_data.max()
            if vmax - vmin > 1e-6:
                img_data = (img_data - vmin) / (vmax - vmin)

            # Binarize
            pred_data  = (pred_data  > 0.5).astype(np.float32)
            label_data = (label_data > 0.5).astype(np.float32)

            D = img_data.shape[2]
            for s in range(D):
                self.slices.append((
                    img_data[:, :, s].copy(),
                    pred_data[:, :, s].copy(),
                    label_data[:, :, s].copy()
                ))

        if missing_pred > 0:
            print(f"  [WARN] Missing predictions: {missing_pred} cases")
        if missing_label > 0:
            print(f"  [WARN] Missing fixed labels: {missing_label} cases")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        mri, pred, label = self.slices[idx]

        if self.augment:
            mri, pred, label = augment_slice(mri, pred, label)

        inp = np.stack([mri, pred], axis=0).astype(np.float32)  # (2, H, W)
        return (torch.from_numpy(inp),
                torch.from_numpy(label[None]).float())           # (1, H, W)

# =============================================================================
# METRICS
# =============================================================================

def dice_numpy(pred_bin, gt_bin):
    pred_bin = pred_bin.astype(bool)
    gt_bin   = gt_bin.astype(bool)
    inter    = (pred_bin & gt_bin).sum()
    denom    = pred_bin.sum() + gt_bin.sum()
    return (2.0 * inter / denom) if denom > 0 else 1.0

# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_fold(fold_idx, train_names, val_names):
    print(f"\n{'='*60}")
    print(f"  FOLD {fold_idx+1} / {NUM_FOLDS}")
    print(f"  Train cases: {len(train_names)}  |  Val cases: {len(val_names)}")
    print(f"{'='*60}")

    fold_dir = os.path.join(RUNS_DIR, f"fold_{fold_idx}")
    os.makedirs(fold_dir, exist_ok=True)

    # Datasets
    train_ds = KidneySliceDataset(train_names, augment=True)
    val_ds   = KidneySliceDataset(val_names,   augment=False)

    print(f"  Train slices: {len(train_ds)}  |  Val slices: {len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=True,  num_workers=0, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0, pin_memory=False)

    # Model
    model     = AttentionUNet(in_channels=2, base_features=BASE_FEAT).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=1)
    criterion = ComprehensiveLoss(bce_w=0.3, dice_w=0.4, focal_w=0.3)

    best_val_dice = 0.0
    history = []

    for epoch in range(1, NUM_EPOCHS + 1):
        # ---- Train ----------------------------------------------------------
        model.train()
        train_loss = 0.0
        for batch_inp, batch_lbl in train_dl:
            batch_inp = batch_inp.to(DEVICE)
            batch_lbl = batch_lbl.to(DEVICE)

            optimizer.zero_grad()
            out  = model(batch_inp)
            loss = criterion(out, batch_lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= max(len(train_dl), 1)

        # ---- Validate -------------------------------------------------------
        model.eval()
        val_loss  = 0.0
        val_dices = []

        with torch.no_grad():
            for batch_inp, batch_lbl in val_dl:
                batch_inp = batch_inp.to(DEVICE)
                batch_lbl = batch_lbl.to(DEVICE)

                out  = model(batch_inp)
                loss = criterion(out, batch_lbl)
                val_loss += loss.item()

                probs = torch.sigmoid(out).cpu().numpy()
                lbls  = batch_lbl.cpu().numpy()
                for p, l in zip(probs, lbls):
                    val_dices.append(dice_numpy(p[0] > 0.5, l[0] > 0.5))

        val_loss /= max(len(val_dl), 1)
        val_dice  = float(np.mean(val_dices)) if val_dices else 0.0

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'val_dice': val_dice
        })

        # ---- Save best model ------------------------------------------------
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': val_dice,
                'fold': fold_idx
            }, os.path.join(fold_dir, "best_model.pth"))

        # ---- Save checkpoint every N epochs ---------------------------------
        if epoch % SAVE_EVERY == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_dice': val_dice
            }, os.path.join(fold_dir, f"checkpoint_ep{epoch}.pth"))

        # ---- Print progress -------------------------------------------------
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val Dice: {val_dice:.4f} | "
                  f"Best: {best_val_dice:.4f}")

        # Log to file
        with open(LOG_FILE, 'a') as f:
            f.write(f"fold{fold_idx}_ep{epoch},"
                    f"{train_loss:.6f},{val_loss:.6f},{val_dice:.6f}\n")

    print(f"\n  ✅ Fold {fold_idx+1} done. Best Val Dice: {best_val_dice:.4f}")
    return best_val_dice, history

# =============================================================================
# MAIN
# =============================================================================

def main():
    # Collect all available cases
    all_images = sorted(glob.glob(os.path.join(IMAGE_DIR, "case_*.nii.gz")))
    all_cases  = [os.path.basename(p).replace(".nii.gz", "") for p in all_images]

    # Filter to only cases that have BOTH prediction AND fixed label
    valid_cases = []
    missing_info = []
    for name in all_cases:
        has_pred  = os.path.isfile(os.path.join(PRED_DIR,  f"{name}.nii.gz"))
        has_label = os.path.isfile(os.path.join(LABEL_DIR, f"{name}.nii.gz"))
        if has_pred and has_label:
            valid_cases.append(name)
        else:
            missing_info.append(f"{name}: pred={has_pred}, label={has_label}")

    print(f"\n{'='*60}")
    print(f"  RETRAIN V2 — Fixed Labels")
    print(f"{'='*60}")
    print(f"  Total images found:  {len(all_cases)}")
    print(f"  Valid cases (both):  {len(valid_cases)}")
    if missing_info:
        print(f"  Missing files ({len(missing_info)} cases):")
        for m in missing_info[:5]:
            print(f"    {m}")
        if len(missing_info) > 5:
            print(f"    ... and {len(missing_info)-5} more")
    print(f"  Device: {DEVICE}")
    print(f"  Epochs: {NUM_EPOCHS}  |  Folds: {NUM_FOLDS}  |  Batch: {BATCH_SIZE}")
    print(f"  Label dir: {LABEL_DIR}")
    print(f"  Output:    {RUNS_DIR}")
    print(f"{'='*60}\n")

    if len(valid_cases) < NUM_FOLDS:
        print("ERROR: Not enough valid cases for cross-validation!")
        return

    # Clear log file
    with open(LOG_FILE, 'w') as f:
        f.write("fold_epoch,train_loss,val_loss,val_dice\n")

    # 5-Fold Cross Validation
    kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    fold_results = []

    total_start = time.time()

    for fold_idx, (train_idx, val_idx) in enumerate(
            kf.split(valid_cases)):
        train_names = [valid_cases[i] for i in train_idx]
        val_names   = [valid_cases[i] for i in val_idx]

        best_dice, history = train_fold(fold_idx, train_names, val_names)
        fold_results.append(best_dice)

        elapsed = (time.time() - total_start) / 60
        remaining = elapsed / (fold_idx + 1) * (NUM_FOLDS - fold_idx - 1)
        print(f"\n  ⏱  Elapsed: {elapsed:.1f} min | "
              f"Est. remaining: {remaining:.1f} min")

    # Final summary
    total_time = (time.time() - total_start) / 60
    print(f"\n{'='*60}")
    print(f"  TRAINING COMPLETE")
    print(f"{'='*60}")
    for i, d in enumerate(fold_results):
        print(f"  Fold {i+1}: Best Val Dice = {d:.4f}")
    print(f"  Mean Val Dice: {np.mean(fold_results):.4f} "
          f"± {np.std(fold_results):.4f}")
    print(f"  Total time: {total_time:.1f} minutes")
    print(f"  Models saved in: {RUNS_DIR}")
    print(f"{'='*60}")

    # Save summary
    summary_path = os.path.join(RUNS_DIR, "training_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("RETRAIN V2 — Fixed Labels Summary\n")
        f.write("="*40 + "\n")
        for i, d in enumerate(fold_results):
            f.write(f"Fold {i+1}: {d:.4f}\n")
        f.write(f"Mean: {np.mean(fold_results):.4f} "
                f"± {np.std(fold_results):.4f}\n")
        f.write(f"Total training time: {total_time:.1f} min\n")

    print(f"\nSummary saved: {summary_path}")

if __name__ == "__main__":
    main()