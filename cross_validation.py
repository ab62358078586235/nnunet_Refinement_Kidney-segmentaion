# cross_validation.py
# Leave-One-Out Cross Validation
# Critical for thesis — validates results on all 13 cases
# ─────────────────────────────────────────────────────────────

import os
import json
import csv
import random
import numpy as np
import nibabel as nib
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from datetime import datetime
import cv2

from models.attention_unet import AttentionUNet
from losses import ComprehensiveLoss
from metrics import compute_all_metrics

print("CROSS VALIDATION STARTING...")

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
    "output_dir"        : "D:/nnUNet/refinement_project/results/loo_cv",
    "epochs"            : 50,
    "lr"                : 1e-3,
    "weight_decay"      : 1e-4,
    "empty_ratio"       : 0.15,
    "min_kidney_voxels" : 10,
    "base_features"     : 16,
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)

# ─────────────────────────────────────────────────────────────
# DATA HELPERS
# ─────────────────────────────────────────────────────────────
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

# ─────────────────────────────────────────────────────────────
# TRAIN ONE FOLD
# ─────────────────────────────────────────────────────────────
def train_fold(train_cases, data_dir, config, device):
    """Train model on all cases EXCEPT the test case."""

    model     = AttentionUNet(in_channels=2,
                              base_features=config['base_features']).to(device)
    optimizer = optim.AdamW(model.parameters(),
                            lr=config['lr'],
                            weight_decay=config['weight_decay'])
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=config['epochs'],
                                  eta_min=1e-6)
    criterion = ComprehensiveLoss()

    best_loss  = float('inf')
    best_state = None

    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0.0
        n_slices   = 0

        for case in train_cases:
            img, pred, gt = load_volume(
                os.path.join(data_dir, "images", case),
                os.path.join(data_dir, "preds",  case),
                os.path.join(data_dir, "labels", case),
            )

            for z in range(img.shape[2]):
                img_s  = img [:,:,z]
                pred_s = pred[:,:,z]
                gt_s   = gt  [:,:,z]

                has_kidney = gt_s.sum() > config['min_kidney_voxels']
                if not has_kidney:
                    if random.random() > config['empty_ratio']:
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

        if avg_loss < best_loss:
            best_loss  = avg_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # Load best weights
    model.load_state_dict(best_state)
    return model

# ─────────────────────────────────────────────────────────────
# INFERENCE ONE CASE
# ─────────────────────────────────────────────────────────────
def infer_case(model, case, data_dir, device):
    """Run inference on one case, return refined volume."""
    model.eval()

    img_nii = nib.load(os.path.join(data_dir, "images", case))
    img     = img_nii.get_fdata().astype(np.float32)
    pred    = nib.load(os.path.join(data_dir, "preds",  case)).get_fdata().astype(np.float32)

    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    img = (img - p1) / (p99 - p1 + 1e-8)

    refined = np.zeros_like(pred)

    with torch.no_grad():
        for z in range(img.shape[2]):
            inp   = np.stack([img[:,:,z], pred[:,:,z]], axis=0)
            inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)
            out   = model(inp_t)
            prob  = torch.sigmoid(out)
            refined[:,:,z] = prob.squeeze().cpu().numpy()

    return (refined > 0.5).astype(np.uint8), img_nii.affine

# ─────────────────────────────────────────────────────────────
# MAIN — LOO-CV LOOP
# ─────────────────────────────────────────────────────────────
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir  = CONFIG['data_dir']
cases     = sorted(os.listdir(os.path.join(data_dir, "images")))

print("=" * 65)
print("LEAVE-ONE-OUT CROSS VALIDATION")
print("=" * 65)
print("Device      :", device)
print("Total cases :", len(cases))
print("Cases       :", cases)
print("=" * 65)

all_results = []

for fold, test_case in enumerate(cases):
    train_cases = [c for c in cases if c != test_case]

    print()
    print("-" * 65)
    print("Fold " + str(fold+1) + "/" + str(len(cases)) +
          "  |  Test: " + test_case)
    print("Train: " + str(train_cases))
    print("-" * 65)

    # Train
    print("  Training...")
    model = train_fold(train_cases, data_dir, CONFIG, device)

    # Infer
    print("  Running inference...")
    refined, affine = infer_case(model, test_case, data_dir, device)

    # Save refined output
    fold_dir = os.path.join(CONFIG['output_dir'], "predictions")
    os.makedirs(fold_dir, exist_ok=True)
    out_path = os.path.join(fold_dir, test_case)
    nib.save(nib.Nifti1Image(refined, affine), out_path)

    # Evaluate
    print("  Evaluating...")
    gt     = nib.load(os.path.join(data_dir, "labels", test_case)).get_fdata()
    nnunet = nib.load(os.path.join(data_dir, "preds",  test_case)).get_fdata()

    nn_metrics  = compute_all_metrics(nnunet,  gt)
    ref_metrics = compute_all_metrics(refined, gt)

    row = {
        "fold"               : fold + 1,
        "case"               : test_case,
        "nnunet_dice"        : nn_metrics['dice'],
        "refined_dice"       : ref_metrics['dice'],
        "delta_dice"         : ref_metrics['dice']  - nn_metrics['dice'],
        "nnunet_hd95"        : nn_metrics['hd95'],
        "refined_hd95"       : ref_metrics['hd95'],
        "delta_hd95"         : ref_metrics['hd95']  - nn_metrics['hd95'],
        "nnunet_assd"        : nn_metrics['assd'],
        "refined_assd"       : ref_metrics['assd'],
        "delta_assd"         : ref_metrics['assd']  - nn_metrics['assd'],
        "nnunet_sensitivity" : nn_metrics['sensitivity'],
        "refined_sensitivity": ref_metrics['sensitivity'],
        "nnunet_specificity" : nn_metrics['specificity'],
        "refined_specificity": ref_metrics['specificity'],
    }
    all_results.append(row)

    print("  Dice  : nnUNet=" + str(round(nn_metrics['dice'],4)) +
          "  Refined=" + str(round(ref_metrics['dice'],4)) +
          "  delta=" + str(round(row['delta_dice'],4)))
    print("  HD95  : nnUNet=" + str(round(nn_metrics['hd95'],2)) +
          "  Refined=" + str(round(ref_metrics['hd95'],2)))

    # Free GPU memory
    del model
    torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────
# AGGREGATE RESULTS
# ─────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("LOO-CV FINAL RESULTS")
print("=" * 65)

for metric in ['dice', 'hd95', 'assd']:
    nn_vals  = [r['nnunet_'  + metric] for r in all_results]
    rf_vals  = [r['refined_' + metric] for r in all_results]
    deltas   = [r['delta_'   + metric] for r in all_results]

    print()
    print(metric.upper() + ":")
    print("  nnUNet  : " + str(round(np.mean(nn_vals),4)) +
          " +/- " + str(round(np.std(nn_vals),4)))
    print("  Refined : " + str(round(np.mean(rf_vals),4)) +
          " +/- " + str(round(np.std(rf_vals),4)))
    print("  Delta   : " + str(round(np.mean(deltas),4)))

dice_improved = sum(1 for r in all_results if r['delta_dice'] > 0)
print()
print("Dice improved : " + str(dice_improved) + "/" + str(len(all_results)) + " cases")

# ─────────────────────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────────────────────
# CSV
csv_path = os.path.join(CONFIG['output_dir'], "loo_cv_results.csv")
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
    writer.writeheader()
    writer.writerows(all_results)
print()
print("CSV saved    : " + csv_path)

# JSON summary
summary = {}
for metric in ['dice', 'hd95', 'assd']:
    nn_vals = [r['nnunet_'  + metric] for r in all_results]
    rf_vals = [r['refined_' + metric] for r in all_results]
    summary[metric] = {
        'nnunet_mean'  : float(np.mean(nn_vals)),
        'nnunet_std'   : float(np.std(nn_vals)),
        'refined_mean' : float(np.mean(rf_vals)),
        'refined_std'  : float(np.std(rf_vals)),
        'delta_mean'   : float(np.mean([r['delta_' + metric]
                                        for r in all_results])),
    }

json_path = os.path.join(CONFIG['output_dir'], "loo_cv_summary.json")
with open(json_path, 'w') as f:
    json.dump(summary, f, indent=2)
print("JSON saved   : " + json_path)

# ─────────────────────────────────────────────────────────────
# PLOT
# ─────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

case_ids = [r['case'].replace('.nii.gz','') for r in all_results]
x        = np.arange(len(case_ids))
width    = 0.35

# Plot 1: Dice per case
fig, ax = plt.subplots(figsize=(14, 6))
nn_dice  = [r['nnunet_dice']  for r in all_results]
rf_dice  = [r['refined_dice'] for r in all_results]

ax.bar(x - width/2, nn_dice, width,
       label='nnU-Net',  color='steelblue',  alpha=0.85)
ax.bar(x + width/2, rf_dice, width,
       label='Refined',  color='darkorange', alpha=0.85)

ax.axhline(y=np.mean(nn_dice), color='steelblue',
           linestyle='--', alpha=0.6,
           label='nnU-Net mean=' + str(round(np.mean(nn_dice),4)))
ax.axhline(y=np.mean(rf_dice), color='darkorange',
           linestyle='--', alpha=0.6,
           label='Refined mean=' + str(round(np.mean(rf_dice),4)))

ax.set_xlabel('Cases (LOO-CV)', fontsize=12)
ax.set_ylabel('Dice Score',     fontsize=12)
ax.set_title('LOO-CV: Dice Score per Case',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(case_ids, rotation=30, ha='right')
ax.set_ylim(0, 1.05)
ax.legend(fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plot1 = os.path.join(CONFIG['output_dir'], "loo_cv_dice.png")
plt.savefig(plot1, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved   : " + plot1)

# Plot 2: Delta Dice per case
fig, ax = plt.subplots(figsize=(14, 5))
deltas = [r['delta_dice'] for r in all_results]
colors = ['green' if d > 0 else 'red' for d in deltas]

bars = ax.bar(x, deltas, color=colors, alpha=0.8,
              edgecolor='black', linewidth=0.5)

for bar, d in zip(bars, deltas):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + (0.001 if d >= 0 else -0.003),
            str(round(d,4)),
            ha='center',
            va='bottom' if d >= 0 else 'top',
            fontsize=9)

ax.axhline(y=0, color='black', linewidth=1.0)
ax.axhline(y=np.mean(deltas), color='blue',
           linestyle='--', linewidth=1.5,
           label='Mean delta=' + str(round(np.mean(deltas),4)))

ax.set_xlabel('Cases (LOO-CV)',          fontsize=12)
ax.set_ylabel('Delta Dice',              fontsize=12)
ax.set_title('LOO-CV: Per-Case Dice Improvement',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(case_ids, rotation=30, ha='right')
ax.legend(fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plot2 = os.path.join(CONFIG['output_dir'], "loo_cv_delta.png")
plt.savefig(plot2, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved   : " + plot2)

print()
print("=" * 65)
print("LOO-CV COMPLETE!")
print("=" * 65)