import os
import sys
import time
import glob
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from sklearn.model_selection import KFold
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from scipy.ndimage import rotate, zoom, gaussian_filter

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

BASE_DIR  = r"\\ckm424\D$\nnUNet\refinement_project"
IMAGE_DIR = os.path.join(BASE_DIR, "dataset_v2", "images")
LABEL_DIR = os.path.join(BASE_DIR, "dataset_v2", "labels_fixed")
PRED_DIR  = r"\\ckm424\D$\nnUNet\predict_output_v2"
RUNS_DIR  = os.path.join(BASE_DIR, "runs_v3")
LOG_FILE  = os.path.join(RUNS_DIR, "training_log.txt")

os.makedirs(RUNS_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)
from models.attention_unet import AttentionUNet

NUM_FOLDS  = 5
NUM_EPOCHS = 200
BATCH_SIZE = 16
LR         = 1e-3
BASE_FEAT  = 32
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("="*60)
print("  RETRAIN SERVER — RTX A6000")
print(f"  Device:     {DEVICE}")
if torch.cuda.is_available():
    print(f"  GPU:        {torch.cuda.get_device_name(0)}")
    mem = torch.cuda.get_device_properties(0).total_memory
    print(f"  GPU Memory: {mem/1e9:.1f} GB")
print(f"  Batch size: {BATCH_SIZE}")
print(f"  Epochs:     {NUM_EPOCHS}")
print(f"  Output:     {RUNS_DIR}")
print("="*60)


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):
        p = torch.sigmoid(logits).view(-1)
        t = targets.view(-1)
        return 1 - (2*(p*t).sum() + self.smooth) / (p.sum() + t.sum() + self.smooth)


class FocalLoss(nn.Module):
    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, reduction='none')
        pt = torch.where(targets == 1,
                         torch.sigmoid(logits),
                         1 - torch.sigmoid(logits))
        return (0.25 * (1 - pt) ** 2 * bce).mean()


class ComprehensiveLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce   = nn.BCEWithLogitsLoss()
        self.dice  = DiceLoss()
        self.focal = FocalLoss()

    def forward(self, logits, targets):
        return (0.3 * self.bce(logits, targets) +
                0.4 * self.dice(logits, targets) +
                0.3 * self.focal(logits, targets))


def augment_slice(mri, pred, label):
    combined = np.stack([mri, pred, label], axis=0)
    if random.random() > 0.5:
        combined = combined[:, :, ::-1].copy()
    if random.random() > 0.5:
        combined = combined[:, ::-1, :].copy()
    if random.random() > 0.5:
        angle = random.uniform(-15, 15)
        combined[0] = rotate(combined[0], angle, reshape=False, order=1)
        combined[1] = rotate(combined[1], angle, reshape=False, order=0)
        combined[2] = rotate(combined[2], angle, reshape=False, order=0)
    if random.random() > 0.5:
        factor = random.uniform(0.85, 1.15)
        h, w = combined.shape[1:]
        zoomed = zoom(combined, [1, factor, factor], order=1)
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
    mri_out  = combined[0]
    pred_out = (combined[1] > 0.5).astype(np.float32)
    lbl_out  = (combined[2] > 0.5).astype(np.float32)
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
    return np.clip(mri_out, 0, 1), pred_out, lbl_out


class KidneyDataset(Dataset):
    def __init__(self, cases, augment=True):
        self.augment = augment
        self.slices  = []
        skipped = 0
        for name in cases:
            img_p = os.path.join(IMAGE_DIR, f"{name}.nii.gz")
            prd_p = os.path.join(PRED_DIR,  f"{name}.nii.gz")
            lbl_p = os.path.join(LABEL_DIR, f"{name}.nii.gz")
            if not all(os.path.isfile(p) for p in [img_p, prd_p, lbl_p]):
                skipped += 1
                continue
            img = np.asarray(nib.load(img_p).dataobj).astype(np.float32)
            prd = np.asarray(nib.load(prd_p).dataobj).astype(np.float32)
            lbl = np.asarray(nib.load(lbl_p).dataobj).astype(np.float32)
            vmin, vmax = img.min(), img.max()
            if vmax - vmin > 1e-6:
                img = (img - vmin) / (vmax - vmin)
            prd = (prd > 0.5).astype(np.float32)
            lbl = (lbl > 0.5).astype(np.float32)
            for s in range(img.shape[2]):
                self.slices.append((
                    img[:, :, s].copy(),
                    prd[:, :, s].copy(),
                    lbl[:, :, s].copy()
                ))
        if skipped > 0:
            print(f"  [WARN] Skipped {skipped} cases")

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        mri, pred, label = self.slices[idx]
        if self.augment:
            mri, pred, label = augment_slice(mri, pred, label)
        inp = np.stack([mri, pred], axis=0).astype(np.float32)
        return (torch.from_numpy(inp),
                torch.from_numpy(label[None]).float())


def dice_np(p, g):
    p, g = p.astype(bool), g.astype(bool)
    i = (p & g).sum()
    d = p.sum() + g.sum()
    return 2 * i / d if d > 0 else 1.0


def train_fold(fold_idx, train_names, val_names):
    print(f"\n{'='*60}")
    print(f"  FOLD {fold_idx+1} / {NUM_FOLDS}")
    print(f"  Train: {len(train_names)} | Val: {len(val_names)}")
    print(f"{'='*60}")

    fold_dir = os.path.join(RUNS_DIR, f"fold_{fold_idx}")
    os.makedirs(fold_dir, exist_ok=True)

    train_ds = KidneyDataset(train_names, augment=True)
    val_ds   = KidneyDataset(val_names,   augment=False)
    print(f"  Train slices: {len(train_ds)} | Val slices: {len(val_ds)}")

    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE,
                          shuffle=True,  num_workers=0, pin_memory=False)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0, pin_memory=False)

    model     = AttentionUNet(in_channels=2, base_features=BASE_FEAT).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=1)
    criterion = ComprehensiveLoss()
    best_dice = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for x, y in train_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item()
        scheduler.step()
        tr_loss /= max(len(train_dl), 1)

        model.eval()
        vl_loss  = 0.0
        vl_dices = []
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out  = model(x)
                vl_loss += criterion(out, y).item()
                probs = torch.sigmoid(out).cpu().numpy()
                lbls  = y.cpu().numpy()
                for p, l in zip(probs, lbls):
                    vl_dices.append(dice_np(p[0] > 0.5, l[0] > 0.5))
        vl_loss /= max(len(val_dl), 1)
        vl_dice  = float(np.mean(vl_dices)) if vl_dices else 0.0

        if vl_dice > best_dice:
            best_dice = vl_dice
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': vl_dice,
                'fold': fold_idx
            }, os.path.join(fold_dir, "best_model.pth"))

        if epoch % 50 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_dice': vl_dice
            }, os.path.join(fold_dir, f"checkpoint_ep{epoch}.pth"))

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{NUM_EPOCHS} | "
                  f"Train: {tr_loss:.4f} | "
                  f"Val: {vl_loss:.4f} | "
                  f"Dice: {vl_dice:.4f} | "
                  f"Best: {best_dice:.4f}")

        with open(LOG_FILE, 'a') as f:
            f.write(f"fold{fold_idx}_ep{epoch},"
                    f"{tr_loss:.6f},{vl_loss:.6f},{vl_dice:.6f}\n")

    print(f"\n  Fold {fold_idx+1} done. Best Val Dice: {best_dice:.4f}")
    return best_dice


def main():
    all_images  = sorted(glob.glob(os.path.join(IMAGE_DIR, "case_*.nii.gz")))
    all_cases   = [os.path.basename(p).replace(".nii.gz", "")
                   for p in all_images]
    valid_cases = [
        n for n in all_cases
        if os.path.isfile(os.path.join(PRED_DIR,  f"{n}.nii.gz")) and
           os.path.isfile(os.path.join(LABEL_DIR, f"{n}.nii.gz"))
    ]

    print(f"  Total cases: {len(all_cases)}")
    print(f"  Valid cases: {len(valid_cases)}")

    with open(LOG_FILE, 'w') as f:
        f.write("fold_epoch,train_loss,val_loss,val_dice\n")

    kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)
    fold_results = []
    total_start  = time.time()

    for fold_idx, (tr_idx, vl_idx) in enumerate(kf.split(valid_cases)):
        train_names = [valid_cases[i] for i in tr_idx]
        val_names   = [valid_cases[i] for i in vl_idx]
        best_dice   = train_fold(fold_idx, train_names, val_names)
        fold_results.append(best_dice)
        elapsed   = (time.time() - total_start) / 60
        remaining = elapsed / (fold_idx + 1) * (NUM_FOLDS - fold_idx - 1)
        print(f"\n  Elapsed: {elapsed:.1f} min | Remaining: {remaining:.1f} min")

    total_min = (time.time() - total_start) / 60
    print("\n" + "="*60)
    print("  TRAINING COMPLETE")
    print("="*60)
    for i, d in enumerate(fold_results):
        print(f"  Fold {i+1}: {d:.4f}")
    print(f"  Mean: {np.mean(fold_results):.4f} +/- {np.std(fold_results):.4f}")
    print(f"  Time: {total_min:.1f} minutes")

    summary = os.path.join(RUNS_DIR, "training_summary.txt")
    with open(summary, 'w') as f:
        f.write("RETRAIN SERVER — RTX A6000\n")
        f.write("="*40 + "\n")
        for i, d in enumerate(fold_results):
            f.write(f"Fold {i+1}: {d:.4f}\n")
        f.write(f"Mean: {np.mean(fold_results):.4f} +/- {np.std(fold_results):.4f}\n")
        f.write(f"Time: {total_min:.1f} min\n")
    print(f"Summary saved: {summary}")


if __name__ == "__main__":
    main()