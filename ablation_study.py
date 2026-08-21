# ablation_study.py
# Systematic ablation to justify design choices
# Compares: architecture, loss function, augmentation
# ─────────────────────────────────────────────────────────────

import os
import csv
import json
import random
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from datetime import datetime
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.simple_cnn      import SimpleCNN
from models.unet2d          import UNet2D
from models.attention_unet  import AttentionUNet
from losses                 import DiceLoss, CombinedLoss, ComprehensiveLoss
from metrics                import dice_score

print("ABLATION STUDY STARTING...")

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
# PATHS
# ─────────────────────────────────────────────────────────────
DATA_DIR   = "D:/nnUNet/refinement_project/dataset"
OUTPUT_DIR = "D:/nnUNet/refinement_project/results/ablation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# ABLATION CONFIGURATIONS
# ─────────────────────────────────────────────────────────────
CONFIGS = [
    {
        "name"        : "SimpleCNN_BCE",
        "description" : "Baseline: 3-layer CNN + BCE loss",
        "model"       : "simple_cnn",
        "loss"        : "bce",
        "augmentation": False,
        "epochs"      : 50,
        "lr"          : 1e-3,
        "base_features": 16,
    },
    {
        "name"        : "SimpleCNN_BCE_Dice",
        "description" : "3-layer CNN + BCE + Dice loss",
        "model"       : "simple_cnn",
        "loss"        : "bce_dice",
        "augmentation": False,
        "epochs"      : 50,
        "lr"          : 1e-3,
        "base_features": 16,
    },
    {
        "name"        : "UNet2D_BCE_Dice",
        "description" : "U-Net 2D + BCE + Dice loss",
        "model"       : "unet2d",
        "loss"        : "bce_dice",
        "augmentation": False,
        "epochs"      : 50,
        "lr"          : 1e-3,
        "base_features": 16,
    },
    {
        "name"        : "UNet2D_BCE_Dice_Aug",
        "description" : "U-Net 2D + BCE + Dice + Augmentation",
        "model"       : "unet2d",
        "loss"        : "bce_dice",
        "augmentation": True,
        "epochs"      : 50,
        "lr"          : 1e-3,
        "base_features": 16,
    },
    {
        "name"        : "AttentionUNet_Full",
        "description" : "Attention U-Net + BCE+Dice+Focal + Aug (OURS)",
        "model"       : "attention_unet",
        "loss"        : "comprehensive",
        "augmentation": True,
        "epochs"      : 50,
        "lr"          : 1e-3,
        "base_features": 16,
    },
]

# ─────────────────────────────────────────────────────────────
# HELPERS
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

def get_model(config, device):
    """Build model from config."""
    name = config['model']
    bf   = config['base_features']
    if name == 'simple_cnn':
        return SimpleCNN().to(device)
    elif name == 'unet2d':
        return UNet2D(in_channels=2, base_features=bf).to(device)
    elif name == 'attention_unet':
        return AttentionUNet(in_channels=2, base_features=bf).to(device)
    else:
        raise ValueError("Unknown model: " + name)

def get_loss(config):
    """Build loss function from config."""
    name = config['loss']
    if name == 'bce':
        return nn.BCEWithLogitsLoss()
    elif name == 'bce_dice':
        return CombinedLoss(bce_weight=0.5, dice_weight=0.5)
    elif name == 'comprehensive':
        return ComprehensiveLoss()
    else:
        raise ValueError("Unknown loss: " + name)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ─────────────────────────────────────────────────────────────
# TRAIN ONE CONFIG
# ─────────────────────────────────────────────────────────────
def train_config(config, train_cases, device):
    """Train one ablation configuration."""
    model     = get_model(config, device)
    criterion = get_loss(config)
    optimizer = optim.AdamW(model.parameters(),
                            lr=config['lr'],
                            weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=config['epochs'],
                                  eta_min=1e-6)

    best_loss  = float('inf')
    best_state = None

    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0.0
        n_slices   = 0

        for case in train_cases:
            img, pred, gt = load_volume(
                os.path.join(DATA_DIR, "images", case),
                os.path.join(DATA_DIR, "preds",  case),
                os.path.join(DATA_DIR, "labels", case),
            )

            for z in range(img.shape[2]):
                img_s  = img [:,:,z]
                pred_s = pred[:,:,z]
                gt_s   = gt  [:,:,z]

                # Skip empty slices (15% kept)
                if gt_s.sum() <= 10:
                    if random.random() > 0.15:
                        continue

                # Apply augmentation if enabled
                if config['augmentation']:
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
            best_state = {k: v.clone()
                          for k, v in model.state_dict().items()}

        # Print every 10 epochs
        if (epoch + 1) % 10 == 0:
            print("    Epoch " + str(epoch+1) + "/" +
                  str(config['epochs']) +
                  "  Loss=" + str(round(avg_loss, 5)))

    model.load_state_dict(best_state)
    return model, best_loss

# ─────────────────────────────────────────────────────────────
# EVALUATE ONE CONFIG
# ─────────────────────────────────────────────────────────────
def evaluate_config(model, test_cases, device):
    """Run inference and evaluate on test cases."""
    model.eval()
    all_nn_dice  = []
    all_ref_dice = []

    for case in test_cases:
        img_nifti = nib.load(os.path.join(DATA_DIR, "images", case))
        img       = img_nifti.get_fdata().astype(np.float32)
        pred      = nib.load(os.path.join(DATA_DIR, "preds",  case)).get_fdata().astype(np.float32)
        gt        = nib.load(os.path.join(DATA_DIR, "labels", case)).get_fdata().astype(np.float32)

        # Normalize
        p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
        img_n   = np.clip(img, p1, p99)
        img_n   = (img_n - p1) / (p99 - p1 + 1e-8)

        # Inference
        refined = np.zeros_like(pred)
        with torch.no_grad():
            for z in range(img.shape[2]):
                inp   = np.stack([img_n[:,:,z], pred[:,:,z]], axis=0)
                inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)
                out   = model(inp_t)
                prob  = torch.sigmoid(out)
                refined[:,:,z] = prob.squeeze().cpu().numpy()

        refined_bin = (refined > 0.5).astype(np.float32)

        # Metrics
        nn_d  = dice_score(pred,        gt)
        ref_d = dice_score(refined_bin, gt)

        all_nn_dice .append(nn_d)
        all_ref_dice.append(ref_d)

    return {
        'nn_dice_mean'  : float(np.mean(all_nn_dice)),
        'ref_dice_mean' : float(np.mean(all_ref_dice)),
        'delta_mean'    : float(np.mean(all_ref_dice) -
                                np.mean(all_nn_dice)),
        'nn_dice_std'   : float(np.std(all_nn_dice)),
        'ref_dice_std'  : float(np.std(all_ref_dice)),
        'per_case_nn'   : all_nn_dice,
        'per_case_ref'  : all_ref_dice,
    }

# ─────────────────────────────────────────────────────────────
# MAIN ABLATION LOOP
# ─────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cases  = sorted(os.listdir(os.path.join(DATA_DIR, "images")))

train_cases = cases[:7]
test_cases  = cases[7:]

print("=" * 65)
print("ABLATION STUDY")
print("=" * 65)
print("Device      :", device)
print("Train cases :", train_cases)
print("Test cases  :", test_cases)
print("Configs     :", len(CONFIGS))
print("=" * 65)

all_results = []

for i, config in enumerate(CONFIGS):
    print()
    print("-" * 65)
    print("Config " + str(i+1) + "/" + str(len(CONFIGS)) +
          ": " + config['name'])
    print("  " + config['description'])
    print("-" * 65)

    # Count params
    temp_model = get_model(config, device)
    n_params   = count_params(temp_model)
    del temp_model
    torch.cuda.empty_cache()
    print("  Parameters : " + str(n_params))

    # Train
    print("  Training...")
    model, best_loss = train_config(config, train_cases, device)
    print("  Best loss  : " + str(round(best_loss, 5)))

    # Save model
    model_path = os.path.join(OUTPUT_DIR,
                              config['name'] + "_model.pth")
    torch.save(model.state_dict(), model_path)

    # Evaluate
    print("  Evaluating...")
    metrics = evaluate_config(model, test_cases, device)

    # Store results
    result = {
        'config'       : config['name'],
        'description'  : config['description'],
        'model'        : config['model'],
        'loss'         : config['loss'],
        'augmentation' : config['augmentation'],
        'parameters'   : n_params,
        'best_loss'    : round(best_loss, 5),
        'nn_dice'      : round(metrics['nn_dice_mean'],  4),
        'ref_dice'     : round(metrics['ref_dice_mean'], 4),
        'delta'        : round(metrics['delta_mean'],    4),
        'nn_std'       : round(metrics['nn_dice_std'],   4),
        'ref_std'      : round(metrics['ref_dice_std'],  4),
    }
    all_results.append(result)

    print("  nnUNet Dice : " + str(result['nn_dice']))
    print("  Refined Dice: " + str(result['ref_dice']))
    print("  Delta       : " + str(result['delta']))

    # Free memory
    del model
    torch.cuda.empty_cache()

# ─────────────────────────────────────────────────────────────
# PRINT ABLATION TABLE
# ─────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("ABLATION STUDY RESULTS TABLE")
print("=" * 65)
print("{:<30} {:>10} {:>12} {:>12} {:>10}".format(
    "Config", "Params", "nnUNet Dice", "Ref Dice", "Delta"))
print("-" * 65)

for r in all_results:
    print("{:<30} {:>10} {:>12} {:>12} {:>10}".format(
    r['config'],
    str(r['parameters']),
    str(r['nn_dice']),
    str(r['ref_dice']),
    str(r['delta'])
))

# ─────────────────────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────────────────────
# CSV
csv_path = os.path.join(OUTPUT_DIR, "ablation_results.csv")
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
    writer.writeheader()
    writer.writerows(all_results)
print()
print("CSV saved  : " + csv_path)

# JSON
json_path = os.path.join(OUTPUT_DIR, "ablation_results.json")
with open(json_path, 'w') as f:
    json.dump(all_results, f, indent=2)
print("JSON saved : " + json_path)

# ─────────────────────────────────────────────────────────────
# PLOT ABLATION RESULTS
# ─────────────────────────────────────────────────────────────
config_names = [r['config'].replace('_', '\n') for r in all_results]
nn_dices     = [r['nn_dice']  for r in all_results]
ref_dices    = [r['ref_dice'] for r in all_results]
deltas       = [r['delta']    for r in all_results]
x            = np.arange(len(config_names))
width        = 0.35

# Plot 1: Dice comparison
fig, ax = plt.subplots(figsize=(14, 7))

bars1 = ax.bar(x - width/2, nn_dices,  width,
               label='nnU-Net',  color='steelblue',  alpha=0.85)
bars2 = ax.bar(x + width/2, ref_dices, width,
               label='Refined',  color='darkorange', alpha=0.85)

# Value labels on bars
for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.003,
            str(round(bar.get_height(), 4)),
            ha='center', va='bottom', fontsize=8)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.003,
            str(round(bar.get_height(), 4)),
            ha='center', va='bottom', fontsize=8)

ax.set_xlabel('Configuration',  fontsize=12)
ax.set_ylabel('Mean Dice Score', fontsize=12)
ax.set_title('Ablation Study — Dice Score Comparison',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(config_names, fontsize=9)
ax.set_ylim(0.45, 0.65)
ax.legend(fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plot1 = os.path.join(OUTPUT_DIR, "ablation_dice.png")
plt.savefig(plot1, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved : " + plot1)

# Plot 2: Delta comparison
fig, ax = plt.subplots(figsize=(14, 6))
colors = ['green' if d > 0 else 'red' for d in deltas]
bars   = ax.bar(x, deltas, color=colors, alpha=0.8,
                edgecolor='black', linewidth=0.5)

for bar, d in zip(bars, deltas):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + (0.0005 if d >= 0 else -0.001),
            str(round(d, 4)),
            ha='center',
            va='bottom' if d >= 0 else 'top',
            fontsize=10, fontweight='bold')

ax.axhline(y=0, color='black', linewidth=1.0)
ax.set_xlabel('Configuration',        fontsize=12)
ax.set_ylabel('Delta Dice (Refined - nnUNet)', fontsize=12)
ax.set_title('Ablation Study — Per-Configuration Improvement',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(config_names, fontsize=9)
ax.grid(axis='y', linestyle='--', alpha=0.4)

plt.tight_layout()
plot2 = os.path.join(OUTPUT_DIR, "ablation_delta.png")
plt.savefig(plot2, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved : " + plot2)

# Plot 3: Parameters vs Performance
fig, ax = plt.subplots(figsize=(10, 7))
params  = [r['parameters'] for r in all_results]
names   = [r['config']     for r in all_results]
colors3 = ['steelblue', 'steelblue', 'darkorange',
           'darkorange', 'green']

scatter = ax.scatter(params, ref_dices,
                     c=colors3, s=200,
                     zorder=5, edgecolors='black')

for i, name in enumerate(names):
    ax.annotate(name.replace('_', '\n'),
                (params[i], ref_dices[i]),
                textcoords="offset points",
                xytext=(10, 5), fontsize=8)

ax.set_xlabel('Number of Parameters (log scale)', fontsize=12)
ax.set_ylabel('Mean Refined Dice Score',           fontsize=12)
ax.set_title('Model Complexity vs Performance',
             fontsize=14, fontweight='bold')
ax.set_xscale('log')
ax.grid(linestyle='--', alpha=0.4)

plt.tight_layout()
plot3 = os.path.join(OUTPUT_DIR, "ablation_complexity.png")
plt.savefig(plot3, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved : " + plot3)

# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("ABLATION STUDY COMPLETE!")
print("=" * 65)
print()
print("Files saved to: " + OUTPUT_DIR)
print()
print("Summary:")
best_config = max(all_results, key=lambda r: r['delta'])
print("  Best config : " + best_config['config'])
print("  Best delta  : " + str(best_config['delta']))
print("  Parameters  : " + str(best_config['parameters']))