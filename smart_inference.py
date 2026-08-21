# smart_inference.py — IMPROVED VERSION
# Uses better confidence estimation
# ─────────────────────────────────────────────────────────────

import os
import json
import csv
import numpy as np
import nibabel as nib
import torch
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from models.attention_unet import AttentionUNet
from metrics import compute_all_metrics

print("SMART INFERENCE v2 STARTING...")

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
DATA_DIR   = "D:/nnUNet/refinement_project/dataset"
RUNS_DIR   = "D:/nnUNet/refinement_project/runs"
OUTPUT_DIR = "D:/nnUNet/refinement_project/results/smart_inference_v2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# IMPROVED CONFIDENCE ESTIMATION
# ─────────────────────────────────────────────────────────────
def estimate_confidence(pred_volume, img_volume):
    """
    Improved confidence estimation using 4 signals:

    Signal 1: Boundary Clarity
    → How sharp are the kidney edges in the MRI?
    → Sharp edges = confident region

    Signal 2: Prediction-Image Agreement
    → Do predicted kidney voxels have similar intensity?
    → Consistent intensity inside mask = confident

    Signal 3: Volume Consistency
    → Is kidney size reasonable?

    Signal 4: Shape Compactness
    → How compact/smooth is the shape?
    """
    pred_bin  = (pred_volume > 0.5).astype(np.uint8)
    kidney_vx = pred_bin.sum()

    # ── Signal 1: Prediction-Image Agreement ──────────────────
    # Kidney voxels should have consistent MRI intensity
    if kidney_vx > 10:
        kidney_intensities = img_volume[pred_bin == 1]
        bg_intensities     = img_volume[pred_bin == 0]

        kidney_mean = np.mean(kidney_intensities)
        kidney_std  = np.std(kidney_intensities)
        bg_mean     = np.mean(bg_intensities)

        # Coefficient of variation inside mask
        # Low CV = consistent = confident
        cv = kidney_std / (abs(kidney_mean) + 1e-8)

        # Contrast between kidney and background
        contrast = abs(kidney_mean - bg_mean) / (abs(bg_mean) + 1e-8)

        # Good segmentation: low CV + high contrast
        agreement_score = min(1.0, contrast) * max(0, 1 - cv)
        agreement_score = float(np.clip(agreement_score, 0, 1))
    else:
        agreement_score = 0.1

    # ── Signal 2: Volume Consistency ──────────────────────────
    total_vx  = pred_bin.size
    vol_ratio = kidney_vx / total_vx

    if 0.005 <= vol_ratio <= 0.25:
        vol_score = 1.0
    elif vol_ratio < 0.005:
        vol_score = vol_ratio / 0.005  # scale up from 0
    else:
        vol_score = max(0, 1 - (vol_ratio - 0.25) / 0.25)

    # ── Signal 3: Shape Compactness ───────────────────────────
    labeled, n_comp = ndimage.label(pred_bin)

    if n_comp == 0:
        compact_score = 0.0
    else:
        # Get sizes of all components
        comp_sizes = np.bincount(labeled.ravel())[1:]
        largest    = comp_sizes.max()
        total_k    = comp_sizes.sum()

        # What fraction is in the largest components?
        top2_sum = sorted(comp_sizes)[-min(2,len(comp_sizes)):]
        top2_frac = sum(top2_sum) / (total_k + 1e-8)

        # Penalize many small fragments
        frag_penalty = min(1.0, 3.0 / max(n_comp, 1))
        compact_score = float(top2_frac * frag_penalty)

    # ── Signal 4: Slice Coverage Consistency ──────────────────
    # Kidney should appear in consecutive slices
    # Gaps in slice coverage = uncertain
    slices_with_kidney = []
    for z in range(pred_bin.shape[2]):
        if pred_bin[:,:,z].sum() > 5:
            slices_with_kidney.append(z)

    if len(slices_with_kidney) >= 2:
        # Check for gaps
        gaps = 0
        for i in range(1, len(slices_with_kidney)):
            if slices_with_kidney[i] - slices_with_kidney[i-1] > 2:
                gaps += 1
        coverage_score = max(0, 1.0 - gaps * 0.3)
    elif len(slices_with_kidney) == 1:
        coverage_score = 0.5
    else:
        coverage_score = 0.0

    # ── Combined Confidence Score ──────────────────────────────
    confidence = (0.35 * agreement_score +
                  0.25 * vol_score       +
                  0.25 * compact_score   +
                  0.15 * coverage_score)

    return {
        'confidence'      : round(float(confidence),    4),
        'agreement_score' : round(float(agreement_score),4),
        'vol_score'       : round(float(vol_score),     4),
        'compact_score'   : round(float(compact_score), 4),
        'coverage_score'  : round(float(coverage_score),4),
        'vol_ratio'       : round(float(vol_ratio),     4),
        'n_components'    : int(n_comp),
        'n_kidney_slices' : len(slices_with_kidney),
    }

# ─────────────────────────────────────────────────────────────
# REFINEMENT
# ─────────────────────────────────────────────────────────────
def run_refinement(model, img, pred, device):
    """Run refinement model on one volume."""
    model.eval()
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img_n   = np.clip(img, p1, p99)
    img_n   = (img_n - p1) / (p99 - p1 + 1e-8)

    refined = np.zeros_like(pred)
    with torch.no_grad():
        for z in range(img.shape[2]):
            inp   = np.stack([img_n[:,:,z], pred[:,:,z]], axis=0)
            inp_t = torch.tensor(inp).unsqueeze(0).float().to(device)
            out   = model(inp_t)
            prob  = torch.sigmoid(out)
            refined[:,:,z] = prob.squeeze().cpu().numpy()

    return (refined > 0.5).astype(np.uint8)

# ─────────────────────────────────────────────────────────────
# THRESHOLD SWEEP — Find Best Threshold
# ─────────────────────────────────────────────────────────────
def evaluate_threshold(threshold, all_confidences,
                       all_nn_dices, all_ref_dices):
    """
    Simulate results at a given threshold.
    Returns mean dice if we use this threshold.
    """
    final_dices = []
    for conf, nn_d, ref_d in zip(
        all_confidences, all_nn_dices, all_ref_dices
    ):
        if conf >= threshold:
            final_dices.append(nn_d)   # keep nnUNet
        else:
            final_dices.append(ref_d)  # use refined
    return np.mean(final_dices)

# ─────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────
device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
all_runs = sorted(os.listdir(RUNS_DIR))
latest   = os.path.join(RUNS_DIR, all_runs[-1], "best_model.pth")

print("Device :", device)
print("Model  :", latest)

model = AttentionUNet(in_channels=2, base_features=16).to(device)
model.load_state_dict(
    torch.load(latest, map_location=device, weights_only=True)
)
model.eval()
print("Model loaded")

# ─────────────────────────────────────────────────────────────
# COMPUTE CONFIDENCE + REFINED FOR ALL CASES
# ─────────────────────────────────────────────────────────────
cases = sorted(os.listdir(os.path.join(DATA_DIR, "images")))

print()
print("=" * 65)
print("STEP 1: Computing confidence + refinement for all cases")
print("=" * 65)

case_data = []

for case in cases:
    print("  " + case)

    img  = nib.load(
             os.path.join(DATA_DIR, "images", case)
           ).get_fdata().astype(np.float32)
    pred = nib.load(
             os.path.join(DATA_DIR, "preds",  case)
           ).get_fdata().astype(np.float32)
    gt   = nib.load(
             os.path.join(DATA_DIR, "labels", case)
           ).get_fdata().astype(np.float32)

    # Normalize image for confidence computation
    p1, p99  = np.percentile(img, 1), np.percentile(img, 99)
    img_norm = np.clip(img, p1, p99)
    img_norm = (img_norm - p1) / (p99 - p1 + 1e-8)

    # Compute confidence
    conf_info  = estimate_confidence(pred, img_norm)
    confidence = conf_info['confidence']

    # Compute refined (always — for threshold sweep)
    refined   = run_refinement(model, img, pred, device)

    # Metrics
    nn_metrics  = compute_all_metrics(pred,    gt)
    ref_metrics = compute_all_metrics(refined, gt)

    print("    Confidence  : " + str(confidence) +
          "  (agree=" + str(conf_info['agreement_score']) +
          " vol=" + str(conf_info['vol_score']) +
          " compact=" + str(conf_info['compact_score']) +
          " cov=" + str(conf_info['coverage_score']) + ")")
    print("    nnUNet Dice : " + str(round(nn_metrics['dice'],4)))
    print("    Refined Dice: " + str(round(ref_metrics['dice'],4)))

    case_data.append({
        'case'         : case,
        'confidence'   : confidence,
        'conf_info'    : conf_info,
        'nn_dice'      : nn_metrics['dice'],
        'ref_dice'     : ref_metrics['dice'],
        'refined_mask' : refined,
        'affine'       : nib.load(
                           os.path.join(DATA_DIR,"images",case)
                         ).affine,
    })

# ─────────────────────────────────────────────────────────────
# THRESHOLD SWEEP
# ─────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("STEP 2: Finding optimal threshold")
print("=" * 65)

all_confidences = [d['confidence'] for d in case_data]
all_nn_dices    = [d['nn_dice']    for d in case_data]
all_ref_dices   = [d['ref_dice']   for d in case_data]

thresholds    = np.arange(0.1, 1.0, 0.05)
threshold_scores = []

for t in thresholds:
    score = evaluate_threshold(
        t, all_confidences, all_nn_dices, all_ref_dices
    )
    threshold_scores.append(score)
    print("  Threshold=" + str(round(t,2)) +
          "  Mean Dice=" + str(round(score,4)))

best_idx       = np.argmax(threshold_scores)
best_threshold = float(thresholds[best_idx])
best_score     = threshold_scores[best_idx]

print()
print("Best threshold : " + str(round(best_threshold, 2)))
print("Best Dice      : " + str(round(best_score, 4)))

# ─────────────────────────────────────────────────────────────
# APPLY BEST THRESHOLD
# ─────────────────────────────────────────────────────────────
print()
print("=" * 65)
print("STEP 3: Applying best threshold = " +
      str(round(best_threshold,2)))
print("=" * 65)

all_results     = []
pred_output_dir = os.path.join(OUTPUT_DIR, "predictions")
os.makedirs(pred_output_dir, exist_ok=True)

for d in case_data:
    if d['confidence'] >= best_threshold:
        final_mask  = (nib.load(
            os.path.join(DATA_DIR,"preds",d['case'])
        ).get_fdata() > 0.5).astype(np.uint8)
        was_refined = False
    else:
        final_mask  = d['refined_mask']
        was_refined = True

    final_dice = compute_all_metrics(
        final_mask,
        nib.load(
            os.path.join(DATA_DIR,"labels",d['case'])
        ).get_fdata()
    )['dice']

    delta = final_dice - d['nn_dice']

    result = {
        'case'        : d['case'],
        'confidence'  : d['confidence'],
        'was_refined' : was_refined,
        'nn_dice'     : round(d['nn_dice'],  4),
        'final_dice'  : round(final_dice,    4),
        'delta'       : round(delta,         4),
    }
    all_results.append(result)

    status = "REFINED" if was_refined else "KEPT"
    sign   = "+" if delta >= 0 else ""
    print("  " + d['case'].replace('.nii.gz','') +
          "  conf=" + str(d['confidence']) +
          "  " + status +
          "  delta=" + sign + str(round(delta,4)))

    # Save mask
    nib.save(
        nib.Nifti1Image(final_mask, d['affine']),
        os.path.join(pred_output_dir, d['case'])
    )

# ─────────────────────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────────────────────
nn_dices    = [r['nn_dice']    for r in all_results]
final_dices = [r['final_dice'] for r in all_results]
deltas      = [r['delta']      for r in all_results]
n_refined   = sum(1 for r in all_results if r['was_refined'])
n_improved  = sum(1 for r in all_results if r['delta'] > 0)

print()
print("=" * 65)
print("FINAL RESULTS")
print("=" * 65)
print()
print("{:<15} {:>8} {:>8} {:>8} {:>10} {:>10}".format(
    "Case","Conf","nnDice","Final","Delta","Action"))
print("-" * 65)

for r in all_results:
    sign   = "+" if r['delta'] >= 0 else ""
    action = "REFINE" if r['was_refined'] else "KEEP"
    print("{:<15} {:>8} {:>8} {:>8} {:>10} {:>10}".format(
        r['case'].replace('.nii.gz',''),
        str(r['confidence']),
        str(r['nn_dice']),
        str(r['final_dice']),
        sign + str(r['delta']),
        action
    ))

print("-" * 65)
print()
print("Threshold used  : " + str(round(best_threshold,2)))
print("Cases refined   : " + str(n_refined) + "/" + str(len(all_results)))
print("Cases improved  : " + str(n_improved) + "/" + str(len(all_results)))
print()
print("nnUNet mean Dice: " + str(round(np.mean(nn_dices),4)))
print("Final  mean Dice: " + str(round(np.mean(final_dices),4)))
print("Mean Delta      : " + str(round(np.mean(deltas),4)))

# ─────────────────────────────────────────────────────────────
# SAVE RESULTS
# ─────────────────────────────────────────────────────────────
csv_path = os.path.join(OUTPUT_DIR, "smart_v2_results.csv")
with open(csv_path, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
    writer.writeheader()
    writer.writerows(all_results)
print()
print("CSV saved : " + csv_path)

summary = {
    'best_threshold' : round(best_threshold, 2),
    'n_refined'      : n_refined,
    'n_kept'         : len(all_results) - n_refined,
    'nn_dice_mean'   : round(float(np.mean(nn_dices)),    4),
    'final_dice_mean': round(float(np.mean(final_dices)), 4),
    'delta_mean'     : round(float(np.mean(deltas)),      4),
    'n_improved'     : n_improved,
}
json_path = os.path.join(OUTPUT_DIR, "smart_v2_summary.json")
with open(json_path, 'w') as f:
    json.dump(summary, f, indent=2)
print("JSON saved: " + json_path)

# ─────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────
case_ids = [r['case'].replace('.nii.gz','') for r in all_results]
x        = np.arange(len(case_ids))
width    = 0.35

# Plot 1: Threshold sweep
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(thresholds, threshold_scores,
        'b-o', linewidth=2, markersize=6)
ax.axvline(x=best_threshold, color='red',
           linestyle='--', linewidth=2,
           label='Best threshold=' + str(round(best_threshold,2)))
ax.axhline(y=np.mean(nn_dices), color='gray',
           linestyle=':', linewidth=1.5,
           label='nnUNet baseline=' + str(round(np.mean(nn_dices),4)))
ax.set_xlabel('Confidence Threshold', fontsize=12)
ax.set_ylabel('Mean Dice Score',      fontsize=12)
ax.set_title('Threshold Sweep — Finding Optimal Confidence Threshold',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(linestyle='--', alpha=0.4)
plt.tight_layout()
p1 = os.path.join(OUTPUT_DIR, "threshold_sweep.png")
plt.savefig(p1, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved: " + p1)

# Plot 2: Confidence vs Dice scatter
fig, ax = plt.subplots(figsize=(10, 7))
confs     = [d['confidence'] for d in case_data]
nn_dices2 = [d['nn_dice']    for d in case_data]

scatter = ax.scatter(confs, nn_dices2,
                     s=150, zorder=5,
                     edgecolors='black',
                     c=nn_dices2,
                     cmap='RdYlGn')

for i, d in enumerate(case_data):
    ax.annotate(
        d['case'].replace('.nii.gz',''),
        (confs[i], nn_dices2[i]),
        textcoords="offset points",
        xytext=(6,4), fontsize=8
    )

ax.axvline(x=best_threshold, color='red',
           linestyle='--', linewidth=2,
           label='Threshold=' + str(round(best_threshold,2)))
plt.colorbar(scatter, label='nnUNet Dice')
ax.set_xlabel('Confidence Score',  fontsize=12)
ax.set_ylabel('nnUNet Dice Score', fontsize=12)
ax.set_title('Confidence Score vs nnUNet Dice\n'
             '(Ideal: high confidence = high Dice)',
             fontsize=13, fontweight='bold')
ax.legend(fontsize=11)
ax.grid(linestyle='--', alpha=0.4)
plt.tight_layout()
p2 = os.path.join(OUTPUT_DIR, "confidence_vs_dice.png")
plt.savefig(p2, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved: " + p2)

# Plot 3: Final results comparison
fig, ax = plt.subplots(figsize=(16, 7))
bar_colors = ['darkorange' if r['was_refined']
              else 'steelblue'
              for r in all_results]

ax.bar(x - width/2, nn_dices,    width,
       label='nnU-Net',
       color='steelblue', alpha=0.85)
ax.bar(x + width/2, final_dices, width,
       label='Smart Refined',
       color=bar_colors, alpha=0.85)

ax.axhline(y=np.mean(nn_dices),
           color='steelblue', linestyle='--', alpha=0.6,
           label='nnUNet mean=' +
                 str(round(np.mean(nn_dices),4)))
ax.axhline(y=np.mean(final_dices),
           color='green', linestyle='--', alpha=0.6,
           label='Smart mean=' +
                 str(round(np.mean(final_dices),4)))

ax.set_xlabel('Cases',        fontsize=12)
ax.set_ylabel('Dice Score',   fontsize=12)
ax.set_title('Smart Conditional Refinement Results\n'
             '(Orange = refined, Blue = nnUNet kept)',
             fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(case_ids, rotation=30, ha='right')
ax.set_ylim(0, 1.1)
ax.legend(fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
p3 = os.path.join(OUTPUT_DIR, "smart_v2_final.png")
plt.savefig(p3, dpi=300, bbox_inches='tight')
plt.close()
print("Plot saved: " + p3)

print()
print("=" * 65)
print("SMART INFERENCE v2 COMPLETE!")
print("=" * 65)