# evaluate_v3.py
# Full evaluation on 20 test cases
# ─────────────────────────────────────────────

import os
import csv
import json
import numpy as np
import nibabel as nib
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from models.attention_unet import AttentionUNet
from metrics import compute_all_metrics

print("EVALUATION v3 — 100 CASE DATASET")
print("=" * 60)

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
DATA_DIR    = "D:/nnUNet/refinement_project/dataset_v2"
PRED_DIR    = "D:/nnUNet/predict_output_v2"
RUNS_DIR    = "D:/nnUNet/refinement_project/runs_v2"
OUTPUT_DIR  = "D:/nnUNet/refinement_project/results/evaluation_v3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
# Find latest run
all_runs = sorted(os.listdir(RUNS_DIR))
latest   = os.path.join(RUNS_DIR, all_runs[-1])
model_path = os.path.join(latest, "best_model.pth")
test_cases_path = os.path.join(latest, "test_cases.json")

print("Model    : " + model_path)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device   : " + str(device))

model = AttentionUNet(in_channels=2, base_features=16).to(device)
model.load_state_dict(
    torch.load(model_path, map_location=device, weights_only=True)
)
model.eval()

# Load test cases
with open(test_cases_path) as f:
    test_cases = json.load(f)

print("Test cases: " + str(len(test_cases)))
print()

# ─────────────────────────────────────────────
# RUN INFERENCE + EVALUATE
# ─────────────────────────────────────────────
all_results = []

for case in test_cases:
    print("Case: " + case)

    img_path  = os.path.join(DATA_DIR, "images", case)
    pred_path = os.path.join(PRED_DIR,            case)
    gt_path   = os.path.join(DATA_DIR, "labels",  case)

    if not os.path.exists(img_path):
        print("  MISSING image!")
        continue
    if not os.path.exists(pred_path):
        print("  MISSING prediction!")
        continue
    if not os.path.exists(gt_path):
        print("  MISSING label!")
        continue

    # Load
    img_nii = nib.load(img_path)
    img     = img_nii.get_fdata().astype(np.float32)
    pred    = nib.load(pred_path).get_fdata().astype(np.float32)
    gt      = nib.load(gt_path ).get_fdata().astype(np.float32)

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

    refined_bin = (refined > 0.5).astype(np.uint8)

    # Save refined output
    refined_dir = os.path.join(OUTPUT_DIR, "predictions")
    os.makedirs(refined_dir, exist_ok=True)
    nib.save(
        nib.Nifti1Image(refined_bin, img_nii.affine),
        os.path.join(refined_dir, case)
    )

    # Metrics
    print("  nnUNet metrics:")
    nn_m  = compute_all_metrics(pred,        gt)
    print("  Refined metrics:")
    ref_m = compute_all_metrics(refined_bin, gt)

    row = {
        'case'               : case,
        'nnunet_dice'        : round(nn_m['dice'],        4),
        'refined_dice'       : round(ref_m['dice'],       4),
        'delta_dice'         : round(ref_m['dice'] - nn_m['dice'], 4),
        'nnunet_hd95'        : round(nn_m['hd95'],        2),
        'refined_hd95'       : round(ref_m['hd95'],       2),
        'delta_hd95'         : round(ref_m['hd95'] - nn_m['hd95'], 2),
        'nnunet_sensitivity' : round(nn_m['sensitivity'],  4),
        'refined_sensitivity': round(ref_m['sensitivity'], 4),
        'nnunet_assd'        : round(nn_m['assd'],         2),
        'refined_assd'       : round(ref_m['assd'],        2),
    }
    all_results.append(row)

    sign = "+" if row['delta_dice'] >= 0 else ""
    print("  Dice : " + str(row['nnunet_dice']) +
          " → " + str(row['refined_dice']) +
          " (" + sign + str(row['delta_dice']) + ")")
    print("  HD95 : " + str(row['nnunet_hd95']) +
          " → " + str(row['refined_hd95']))
    print()

# ─────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────
nn_dices   = [r['nnunet_dice']  for r in all_results]
ref_dices  = [r['refined_dice'] for r in all_results]
deltas     = [r['delta_dice']   for r in all_results]
nn_hd95    = [r['nnunet_hd95']  for r in all_results]
ref_hd95   = [r['refined_hd95'] for r in all_results]

improved   = sum(1 for d in deltas if d > 0)
hd_improved = sum(1 for i in range(len(nn_hd95))
                  if ref_hd95[i] < nn_hd95[i])

print("=" * 60)
print("FINAL RESULTS SUMMARY")
print("=" * 60)
print()
print("DICE:")
print("  nnUNet  : " + str(round(np.mean(nn_dices),4)) +
      " +/- " + str(round(np.std(nn_dices),4)))
print("  Refined : " + str(round(np.mean(ref_dices),4)) +
      " +/- " + str(round(np.std(ref_dices),4)))
print("  Delta   : " + str(round(np.mean(deltas),4)))
print("  Improved: " + str(improved) + "/" + str(len(all_results)))
print()
print("HD95:")
print("  nnUNet  : " + str(round(np.mean(nn_hd95),2)))
print("  Refined : " + str(round(np.mean(ref_hd95),2)))
print("  Improved: " + str(hd_improved) + "/" + str(len(all_results)))

# ─────────────────────────────────────────────
# STATISTICAL TEST
# ─────────────────────────────────────────────
from scipy.stats import wilcoxon

print()
print("STATISTICAL SIGNIFICANCE:")
try:
    stat, p_val = wilcoxon(nn_dices, ref_dices)
    print("  Wilcoxon p-value: " + str(round(p_val, 4)))
    if p_val < 0.05:
        print("  Result: STATISTICALLY SIGNIFICANT ✅ (p < 0.05)")
    elif p_val < 0.10:
        print("  Result: MARGINALLY SIGNIFICANT (p < 0.10)")
    else:
        print("  Result: NOT significant (p > 0.05)")
except Exception as e:
    print("  Could not compute: " + str(e))

# ─────────────────────────────────────────────
# SAVE CSV
# ─────────────────────────────────────────────
csv_path = os.path.join(OUTPUT_DIR, "results_v3.csv")
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
    writer.writeheader()
    writer.writerows(all_results)
print()
print("CSV saved: " + csv_path)

# ─────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────
case_ids = [r['case'].replace('.nii.gz','') for r in all_results]
x        = np.arange(len(case_ids))
width    = 0.35

# Plot 1: Dice comparison
fig, ax = plt.subplots(figsize=(16, 7))
ax.bar(x - width/2, nn_dices,  width,
       label='nnU-Net',  color='steelblue',  alpha=0.85)
ax.bar(x + width/2, ref_dices, width,
       label='Refined',  color='darkorange', alpha=0.85)

ax.axhline(y=np.mean(nn_dices),
           color='steelblue',  linestyle='--', alpha=0.6,
           label='nnUNet mean=' + str(round(np.mean(nn_dices),4)))
ax.axhline(y=np.mean(ref_dices),
           color='darkorange', linestyle='--', alpha=0.6,
           label='Refined mean=' + str(round(np.mean(ref_dices),4)))

ax.set_xlabel('Test Cases',   fontsize=12)
ax.set_ylabel('Dice Score',   fontsize=12)
ax.set_title('100-Case Dataset: nnU-Net vs Refined (n=20 test)',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(case_ids, rotation=45, ha='right', fontsize=8)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
p1 = os.path.join(OUTPUT_DIR, "dice_comparison_v3.png")
plt.savefig(p1, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved: " + p1)

# Plot 2: Delta dice
fig, ax = plt.subplots(figsize=(16, 6))
colors = ['green' if d > 0 else 'red' for d in deltas]
bars   = ax.bar(x, deltas, color=colors, alpha=0.85,
                edgecolor='black', linewidth=0.5)

for bar, d in zip(bars, deltas):
    sign = "+" if d >= 0 else ""
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + (0.001 if d >= 0 else -0.002),
            sign + str(round(d,4)),
            ha='center',
            va='bottom' if d >= 0 else 'top',
            fontsize=8)

ax.axhline(y=0, color='black', linewidth=1.0)
ax.axhline(y=np.mean(deltas), color='blue',
           linestyle='--', linewidth=1.5,
           label='Mean Δ=' + str(round(np.mean(deltas),4)))
ax.set_xlabel('Test Cases',              fontsize=12)
ax.set_ylabel('Δ Dice (Refined-nnUNet)', fontsize=12)
ax.set_title('Per-Case Dice Improvement (n=20 test cases)',
             fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(case_ids, rotation=45, ha='right', fontsize=8)
ax.legend(fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
p2 = os.path.join(OUTPUT_DIR, "delta_dice_v3.png")
plt.savefig(p2, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved: " + p2)

print()
print("=" * 60)
print("EVALUATION COMPLETE!")
print("=" * 60)
print("Results: " + OUTPUT_DIR)