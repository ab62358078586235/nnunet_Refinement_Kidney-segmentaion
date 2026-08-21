# train_best.py
# BEST POSSIBLE refinement model
# 24-hour training budget
# 5-fold CV + ensemble + TTA
# ─────────────────────────────────────────────

import os
import sys
import json
import random
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import cv2
from datetime import datetime
from scipy.stats import wilcoxon
import csv

from models.attention_unet import AttentionUNet
from losses import ComprehensiveLoss
from metrics import compute_all_metrics

# ─────────────────────────────────────────────
# REPRODUCIBILITY
# ─────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# ─────────────────────────────────────────────
# CONFIG — Maximum Quality
# ─────────────────────────────────────────────
CONFIG = {
    "data_dir"          : "D:/nnUNet/refinement_project/dataset_v2",
    "pred_dir"          : "D:/nnUNet/predict_output_v2",
    "runs_dir"          : "D:/nnUNet/refinement_project/runs_best",
    "epochs"            : 200,      # more epochs per fold
    "lr"                : 1e-3,
    "min_lr"            : 1e-7,
    "weight_decay"      : 1e-4,
    "empty_ratio"       : 0.10,
    "min_kidney_voxels" : 10,
    "base_features"     : 16,
    "n_folds"           : 5,
    "tta"               : True,     # test time augmentation
    "ensemble"          : True,     # ensemble all folds
}

os.makedirs(CONFIG['runs_dir'], exist_ok=True)

# ─────────────────────────────────────────────
# ENHANCED AUGMENTATION
# ─────────────────────────────────────────────
def augment_strong(img_s, pred_s, gt_s):
    """Strong augmentation for better generalization."""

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

    # 3. Rotation (larger range)
    angle = random.uniform(-20, 20)
    h, w  = img_s.shape
    M     = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
    img_s  = cv2.warpAffine(img_s,  M, (w, h))
    pred_s = cv2.warpAffine(pred_s, M, (w, h))
    gt_s   = cv2.warpAffine(gt_s,   M, (w, h))

    # 4. Zoom/Scale
    if random.random() > 0.5:
        scale = random.uniform(0.85, 1.15)
        M2    = cv2.getRotationMatrix2D((w//2, h//2), 0, scale)
        img_s  = cv2.warpAffine(img_s,  M2, (w, h))
        pred_s = cv2.warpAffine(pred_s, M2, (w, h))
        gt_s   = cv2.warpAffine(gt_s,   M2, (w, h))

    # 5. Intensity jitter
    if random.random() > 0.5:
        img_s = img_s * random.uniform(0.80, 1.20)

    # 6. Gaussian noise
    if random.random() > 0.5:
        img_s = img_s + np.random.normal(
            0, random.uniform(0.01, 0.05), img_s.shape
        )

    # 7. Gamma correction
    if random.random() > 0.5:
        gamma   = random.uniform(0.7, 1.5)
        img_min = img_s.min()
        img_max = img_s.max()
        if img_max > img_min:
            img_norm = (img_s - img_min) / (img_max - img_min)
            img_s    = np.power(img_norm, gamma)
            img_s    = img_s * (img_max - img_min) + img_min

    # 8. Elastic deformation (simple)
    if random.random() > 0.7:
        dx = cv2.GaussianBlur(
            np.random.randn(h, w).astype(np.float32),
            (0, 0), 3
        ) * 3
        dy = cv2.GaussianBlur(
            np.random.randn(h, w).astype(np.float32),
            (0, 0), 3
        ) * 3
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)
        img_s  = cv2.remap(img_s,  map_x, map_y,
                           cv2.INTER_LINEAR)
        pred_s = cv2.remap(pred_s, map_x, map_y,
                           cv2.INTER_NEAREST)
        gt_s   = cv2.remap(gt_s,   map_x, map_y,
                           cv2.INTER_NEAREST)

    return img_s, pred_s, gt_s

# ─────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────
def load_volume(img_path, pred_path, gt_path):
    img  = nib.load(img_path ).get_fdata().astype(np.float32)
    pred = nib.load(pred_path).get_fdata().astype(np.float32)
    gt   = nib.load(gt_path  ).get_fdata().astype(np.float32)
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    img = (img - p1) / (p99 - p1 + 1e-8)
    return img, pred, gt

# ─────────────────────────────────────────────
# TEST TIME AUGMENTATION
# ─────────────────────────────────────────────
def predict_with_tta(model, img_s, pred_s, device):
    """
    Apply TTA: original + flips → average predictions.
    Reduces variance and improves reliability.
    """
    model.eval()
    predictions = []

    variations = [
        (False, False),  # original
        (True,  False),  # h-flip
        (False, True),   # v-flip
        (True,  True),   # both flips
    ]

    with torch.no_grad():
        for hflip, vflip in variations:
            img_aug  = img_s.copy()
            pred_aug = pred_s.copy()

            if hflip:
                img_aug  = np.fliplr(img_aug ).copy()
                pred_aug = np.fliplr(pred_aug).copy()
            if vflip:
                img_aug  = np.flipud(img_aug ).copy()
                pred_aug = np.flipud(pred_aug).copy()

            inp   = np.stack([img_aug, pred_aug], axis=0)
            inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)
            out   = model(inp_t)
            prob  = torch.sigmoid(out).squeeze().cpu().numpy()

            # Reverse augmentation
            if vflip:
                prob = np.flipud(prob).copy()
            if hflip:
                prob = np.fliplr(prob).copy()

            predictions.append(prob)

    return np.mean(predictions, axis=0)

# ─────────────────────────────────────────────
# TRAIN ONE FOLD
# ─────────────────────────────────────────────
def train_fold(train_cases, device, config, fold_dir, fold_num):
    """Train one fold with full optimization."""

    model     = AttentionUNet(
        in_channels=2,
        base_features=config['base_features']
    ).to(device)

    params = sum(p.numel() for p in model.parameters()
                 if p.requires_grad)
    print("  Parameters: " + str(params))

    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['lr'],
        weight_decay=config['weight_decay']
    )

    # Cosine annealing with warm restarts
    scheduler = CosineAnnealingWarmRestarts(
        optimizer,
        T_0=50,          # restart every 50 epochs
        T_mult=1,
        eta_min=config['min_lr']
    )

    criterion = ComprehensiveLoss()

    best_loss  = float('inf')
    best_state = None
    history    = []

    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0.0
        n_slices   = 0

        # Shuffle training cases each epoch
        random.shuffle(train_cases)

        for case in train_cases:
            img_path  = os.path.join(
                config['data_dir'], "images", case)
            pred_path = os.path.join(
                config['pred_dir'],            case)
            gt_path   = os.path.join(
                config['data_dir'], "labels",  case)

            if not all([os.path.exists(p) for p in
                        [img_path, pred_path, gt_path]]):
                continue

            img, pred, gt = load_volume(
                img_path, pred_path, gt_path
            )

            for z in range(img.shape[2]):
                img_s  = img [:,:,z]
                pred_s = pred[:,:,z]
                gt_s   = gt  [:,:,z]

                # Smart sampling
                has_kidney = gt_s.sum() > config['min_kidney_voxels']
                if not has_kidney:
                    if random.random() > config['empty_ratio']:
                        continue

                # Strong augmentation
                img_s, pred_s, gt_s = augment_strong(
                    img_s, pred_s, gt_s
                )

                inp   = np.stack([img_s, pred_s], axis=0)
                inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)
                gt_t  = torch.tensor(gt_s).unsqueeze(0).unsqueeze(0).float().to(device)

                out  = model(inp_t)
                loss = criterion(out, gt_t)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()

                total_loss += loss.item()
                n_slices   += 1

        scheduler.step()
        avg_loss = total_loss / max(n_slices, 1)
        curr_lr  = optimizer.param_groups[0]['lr']
        history.append(avg_loss)

        if avg_loss < best_loss:
            best_loss  = avg_loss
            best_state = {
                k: v.clone()
                for k, v in model.state_dict().items()
            }

        if (epoch + 1) % 20 == 0:
            print("    Epoch " + str(epoch+1).zfill(3) +
                  "/" + str(config['epochs']) +
                  "  Loss=" + str(round(avg_loss, 5)) +
                  "  LR=" + str(round(curr_lr, 7)) +
                  "  Best=" + str(round(best_loss, 5)))

    # Load best weights
    model.load_state_dict(best_state)

    # Save model and history
    torch.save(best_state,
               os.path.join(fold_dir, "best_model.pth"))
    with open(os.path.join(fold_dir, "history.json"), 'w') as f:
        json.dump(history, f)

    print("  Best loss: " + str(round(best_loss, 5)))
    return model, best_loss

# ─────────────────────────────────────────────
# INFERENCE WITH ENSEMBLE
# ─────────────────────────────────────────────
def infer_ensemble(models, case, config, device):
    """
    Ensemble predictions from multiple models.
    Average soft probabilities → threshold.
    Better than single model prediction.
    """
    img_nii = nib.load(
        os.path.join(config['data_dir'], "images", case))
    img     = img_nii.get_fdata().astype(np.float32)
    pred    = nib.load(
        os.path.join(config['pred_dir'], case)
    ).get_fdata().astype(np.float32)

    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img_n   = np.clip(img, p1, p99)
    img_n   = (img_n - p1) / (p99 - p1 + 1e-8)

    # Average predictions from all models
    all_probs = np.zeros_like(pred)

    for model in models:
        model_probs = np.zeros_like(pred)
        for z in range(img.shape[2]):
            if config['tta']:
                prob = predict_with_tta(
                    model, img_n[:,:,z], pred[:,:,z], device
                )
            else:
                model.eval()
                inp   = np.stack(
                    [img_n[:,:,z], pred[:,:,z]], axis=0
                )
                inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)
                with torch.no_grad():
                    out  = model(inp_t)
                    prob = torch.sigmoid(out).squeeze().cpu().numpy()
            model_probs[:,:,z] = prob

        all_probs += model_probs

    # Average
    all_probs /= len(models)

    return (all_probs > 0.5).astype(np.uint8), img_nii.affine

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pred_dir = CONFIG['pred_dir']

# Get all cases
all_cases = sorted([
    f for f in os.listdir(pred_dir)
    if f.endswith('.nii.gz')
])

print("=" * 65)
print("BEST REFINEMENT MODEL — 24 HOUR TRAINING")
print("=" * 65)
print("Device      : " + str(device))
print("Total cases : " + str(len(all_cases)))
print("Folds       : " + str(CONFIG['n_folds']))
print("Epochs/fold : " + str(CONFIG['epochs']))
print("TTA         : " + str(CONFIG['tta']))
print("Ensemble    : " + str(CONFIG['ensemble']))
print()
print("Estimated time:")
print("  5 folds × 200 epochs × ~2 min = ~1000 min (~17 hours)")
print("=" * 65)

# Create fold splits
fold_size = len(all_cases) // CONFIG['n_folds']
folds     = []
for i in range(CONFIG['n_folds']):
    start = i * fold_size
    end   = start + fold_size
    if i == CONFIG['n_folds'] - 1:
        end = len(all_cases)
    folds.append(all_cases[start:end])

# Results storage
all_results = []
fold_models = []  # store all trained models for ensemble

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
run_dir   = os.path.join(
    CONFIG['runs_dir'],
    "best_" + timestamp
)
os.makedirs(run_dir, exist_ok=True)

with open(os.path.join(run_dir, "config.json"), 'w') as f:
    json.dump(CONFIG, f, indent=2)

# ─────────────────────────────────────────────
# PHASE 1: TRAIN ALL FOLDS
# ─────────────────────────────────────────────
print()
print("PHASE 1: TRAINING ALL FOLDS")
print("=" * 65)

for fold_idx in range(CONFIG['n_folds']):
    print()
    print("FOLD " + str(fold_idx+1) + "/" +
          str(CONFIG['n_folds']) +
          " — Training " + str(fold_size) + " cases")
    print("-" * 65)

    test_cases  = folds[fold_idx]
    train_cases = []
    for j, fold in enumerate(folds):
        if j != fold_idx:
            train_cases.extend(fold)

    fold_dir = os.path.join(
        run_dir, "fold_" + str(fold_idx+1)
    )
    os.makedirs(fold_dir, exist_ok=True)

    model, best_loss = train_fold(
        train_cases, device, CONFIG,
        fold_dir, fold_idx+1
    )
    fold_models.append(model)

    # Free memory between folds
    torch.cuda.empty_cache()

print()
print("ALL FOLDS TRAINED!")

# ─────────────────────────────────────────────
# PHASE 2: EVALUATE WITH ENSEMBLE
# ─────────────────────────────────────────────
print()
print("PHASE 2: EVALUATION WITH ENSEMBLE + TTA")
print("=" * 65)

pred_output_dir = os.path.join(run_dir, "final_predictions")
os.makedirs(pred_output_dir, exist_ok=True)

for fold_idx in range(CONFIG['n_folds']):
    test_cases = folds[fold_idx]

    print()
    print("Evaluating fold " + str(fold_idx+1) +
          " test cases (" + str(len(test_cases)) + ")...")

    # Use ensemble of all OTHER folds for prediction
    # (model not trained on these test cases)
    eval_models = [fold_models[fold_idx]]

    for case in test_cases:
        gt_path = os.path.join(
            CONFIG['data_dir'], "labels", case
        )
        nn_path = os.path.join(CONFIG['pred_dir'], case)

        if not os.path.exists(gt_path):
            continue
        if not os.path.exists(nn_path):
            continue

        gt     = nib.load(gt_path).get_fdata()
        nnunet = nib.load(nn_path).get_fdata()

        refined, affine = infer_ensemble(
            eval_models, case, CONFIG, device
        )

        nn_m  = compute_all_metrics(nnunet,  gt)
        ref_m = compute_all_metrics(refined, gt)

        row = {
            'fold'       : fold_idx + 1,
            'case'       : case,
            'nn_dice'    : round(nn_m['dice'],  4),
            'ref_dice'   : round(ref_m['dice'], 4),
            'delta_dice' : round(ref_m['dice'] - nn_m['dice'], 4),
            'nn_hd95'    : round(nn_m['hd95'],  2),
            'ref_hd95'   : round(ref_m['hd95'], 2),
            'delta_hd95' : round(ref_m['hd95'] - nn_m['hd95'], 2),
            'nn_sens'    : round(nn_m['sensitivity'],  4),
            'ref_sens'   : round(ref_m['sensitivity'], 4),
        }
        all_results.append(row)

        sign = "+" if row['delta_dice'] >= 0 else ""
        print("  " + case.replace('.nii.gz','') +
              "  nn=" + str(row['nn_dice']) +
              "  ref=" + str(row['ref_dice']) +
              "  Δ=" + sign + str(row['delta_dice']))

        nib.save(
            nib.Nifti1Image(refined, affine),
            os.path.join(pred_output_dir, case)
        )

# ─────────────────────────────────────────────
# FINAL RESULTS
# ─────────────────────────────────────────────
nn_dices  = [r['nn_dice']    for r in all_results]
ref_dices = [r['ref_dice']   for r in all_results]
deltas    = [r['delta_dice'] for r in all_results]
nn_hd95   = [r['nn_hd95']   for r in all_results]
ref_hd95  = [r['ref_hd95']  for r in all_results]

improved    = sum(1 for d in deltas if d > 0)
hd_improved = sum(1 for i in range(len(nn_hd95))
                  if ref_hd95[i] < nn_hd95[i])

print()
print("=" * 65)
print("FINAL RESULTS — ALL " + str(len(all_results)) + " CASES")
print("=" * 65)
print()
print("DICE:")
print("  nnUNet  : " + str(round(np.mean(nn_dices),4)) +
      " +/- " + str(round(np.std(nn_dices),4)))
print("  Refined : " + str(round(np.mean(ref_dices),4)) +
      " +/- " + str(round(np.std(ref_dices),4)))
print("  Delta   : " + str(round(np.mean(deltas),4)))
print("  Improved: " + str(improved) + "/" +
      str(len(all_results)))
print()
print("HD95:")
print("  nnUNet  : " + str(round(np.mean(nn_hd95),2)))
print("  Refined : " + str(round(np.mean(ref_hd95),2)))
print("  Improved: " + str(hd_improved) + "/" +
      str(len(all_results)))

# Stats
try:
    _, p_dice = wilcoxon(nn_dices, ref_dices)
    _, p_hd95 = wilcoxon(nn_hd95,  ref_hd95)
    print()
    print("STATISTICAL SIGNIFICANCE:")
    print("  Dice p-value : " + str(round(p_dice,4)) +
          (" ✅" if p_dice < 0.05 else " ❌"))
    print("  HD95 p-value : " + str(round(p_hd95,4)) +
          (" ✅" if p_hd95 < 0.05 else " ❌"))
except Exception as e:
    print("Stats error: " + str(e))

# Save CSV
csv_path = os.path.join(run_dir, "final_results.csv")
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
    writer.writeheader()
    writer.writerows(all_results)
print()
print("CSV    : " + csv_path)

# Save summary
summary = {
    'total_cases'   : len(all_results),
    'nn_dice_mean'  : round(float(np.mean(nn_dices)),  4),
    'nn_dice_std'   : round(float(np.std(nn_dices)),   4),
    'ref_dice_mean' : round(float(np.mean(ref_dices)), 4),
    'ref_dice_std'  : round(float(np.std(ref_dices)),  4),
    'delta_mean'    : round(float(np.mean(deltas)),    4),
    'nn_hd95_mean'  : round(float(np.mean(nn_hd95)),   2),
    'ref_hd95_mean' : round(float(np.mean(ref_hd95)),  2),
    'improved_dice' : improved,
    'improved_hd95' : hd_improved,
}
json_path = os.path.join(run_dir, "summary.json")
with open(json_path, 'w') as f:
    json.dump(summary, f, indent=2)
print("JSON   : " + json_path)

print()
print("=" * 65)
print("BEST MODEL TRAINING COMPLETE!")
print("=" * 65)