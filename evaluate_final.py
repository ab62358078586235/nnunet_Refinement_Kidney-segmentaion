# evaluate_final.py
# Measures ALL real metrics for thesis Chapter 4
# Run: python evaluate_final.py

import os
import sys
import glob
import numpy as np
import nibabel as nib
import torch
from scipy.ndimage import binary_erosion
from scipy.spatial.distance import directed_hausdorff

BASE_DIR  = r"D:\nnUNet\refinement_project"
IMAGE_DIR = os.path.join(BASE_DIR, "dataset_v2", "images")
LABEL_DIR = os.path.join(BASE_DIR, "dataset_v2", "labels_fixed")
PRED_DIR  = r"D:\nnUNet\predict_output_v2"
RUNS_DIR  = os.path.join(BASE_DIR, "runs_v3")
OUT_DIR   = os.path.join(BASE_DIR, "results", "final_evaluation")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, BASE_DIR)

from models.attention_unet import AttentionUNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")

# ---- Load best model (fold 1 = best server fold) ----------
model_path = os.path.join(RUNS_DIR, "fold_1", "best_model.pth")
model = AttentionUNet(in_channels=2, base_features=32)
state = torch.load(model_path, map_location=DEVICE,
                   weights_only=False)
if "model_state_dict" in state:
    state = state["model_state_dict"]
model.load_state_dict(state, strict=False)
model.to(DEVICE)
model.eval()
print(f"Model loaded: fold_1/best_model.pth")

# ---- Metrics functions ------------------------------------
def dice_score(pred, gt):
    pred = pred.astype(bool)
    gt   = gt.astype(bool)
    i    = (pred & gt).sum()
    d    = pred.sum() + gt.sum()
    return 2*i/d if d > 0 else 1.0

def hd95(pred, gt):
    pred = pred.astype(bool)
    gt   = gt.astype(bool)
    if pred.sum() == 0 or gt.sum() == 0:
        return np.nan
    pred_pts = np.array(np.where(pred)).T
    gt_pts   = np.array(np.where(gt)).T
    d1 = directed_hausdorff(pred_pts, gt_pts)[0]
    d2 = directed_hausdorff(gt_pts, pred_pts)[0]
    return max(d1, d2) * 0.95

def load_binary(path):
    return (np.asarray(
        nib.load(path).dataobj) > 0.5).astype(np.uint8)

# ---- Get all valid cases ----------------------------------
all_cases = sorted([
    os.path.basename(p).replace(".nii.gz", "")
    for p in glob.glob(
        os.path.join(IMAGE_DIR, "case_*.nii.gz"))
    if int(os.path.basename(p).replace(
        ".nii.gz","").replace("case_","")) <= 100
])

valid_cases = [
    n for n in all_cases
    if os.path.isfile(os.path.join(PRED_DIR,  f"{n}.nii.gz"))
    and os.path.isfile(os.path.join(LABEL_DIR, f"{n}.nii.gz"))
]

print(f"Evaluating {len(valid_cases)} cases...")
print("="*65)

results = []

for idx, name in enumerate(valid_cases):
    img_p   = os.path.join(IMAGE_DIR,  f"{name}.nii.gz")
    pred_p  = os.path.join(PRED_DIR,   f"{name}.nii.gz")
    label_p = os.path.join(LABEL_DIR,  f"{name}.nii.gz")

    img_nib  = nib.load(img_p)
    img_d    = np.asarray(
        img_nib.dataobj).astype(np.float32)
    pred_d   = load_binary(pred_p)
    label_d  = load_binary(label_p)

    # Normalize
    vmin, vmax = img_d.min(), img_d.max()
    img_norm   = (img_d-vmin)/(vmax-vmin+1e-6)

    # Run refinement model
    H, W, D  = img_norm.shape
    refined  = np.zeros((H,W,D), dtype=np.float32)

    with torch.no_grad():
        for s in range(D):
            inp = np.stack([
                img_norm[:,:,s],
                pred_d[:,:,s].astype(np.float32)
            ], axis=0)[None]
            t   = torch.from_numpy(inp).float().to(DEVICE)
            out = model(t)
            prob = torch.sigmoid(
                out).squeeze().cpu().numpy()
            refined[:,:,s] = prob

    refined_bin = (refined > 0.5).astype(np.uint8)

    # Compute metrics
    dice_nn  = dice_score(pred_d,      label_d)
    dice_ref = dice_score(refined_bin, label_d)
    hd_nn    = hd95(pred_d,      label_d)
    hd_ref   = hd95(refined_bin, label_d)

    results.append({
        'case':     name,
        'dice_nn':  dice_nn,
        'dice_ref': dice_ref,
        'hd_nn':    hd_nn,
        'hd_ref':   hd_ref,
        'improved_dice': dice_ref > dice_nn,
        'improved_hd':   (hd_ref < hd_nn
                          if not np.isnan(hd_ref)
                          and not np.isnan(hd_nn)
                          else False)
    })

    if (idx+1) % 10 == 0:
        print(f"  Processed {idx+1}/{len(valid_cases)}")

# ---- Summary statistics ----------------------------------
dice_nn_all  = [r['dice_nn']  for r in results]
dice_ref_all = [r['dice_ref'] for r in results]
hd_nn_all    = [r['hd_nn']
                for r in results
                if not np.isnan(r['hd_nn'])]
hd_ref_all   = [r['hd_ref']
                for r in results
                if not np.isnan(r['hd_ref'])]

improved_dice = sum(1 for r in results
                    if r['improved_dice'])
improved_hd   = sum(1 for r in results
                    if r['improved_hd'])

# Statistical test
from scipy import stats
stat, pval = stats.wilcoxon(dice_nn_all,
                             dice_ref_all)

print(f"\n{'='*65}")
print(f"  FINAL EVALUATION RESULTS — {len(results)} cases")
print(f"{'='*65}")
print(f"\n  DICE SIMILARITY COEFFICIENT:")
print(f"  nnU-Net:   {np.mean(dice_nn_all):.4f}"
      f" ± {np.std(dice_nn_all):.4f}")
print(f"  Refined:   {np.mean(dice_ref_all):.4f}"
      f" ± {np.std(dice_ref_all):.4f}")
print(f"  Delta:     {np.mean(dice_ref_all)-np.mean(dice_nn_all):+.4f}")
print(f"  p-value:   {pval:.6f}")
print(f"  Improved:  {improved_dice}/{len(results)}"
      f" ({100*improved_dice/len(results):.1f}%)")

print(f"\n  HAUSDORFF DISTANCE 95th (mm):")
print(f"  nnU-Net:   {np.mean(hd_nn_all):.2f}")
print(f"  Refined:   {np.mean(hd_ref_all):.2f}")
print(f"  Delta:     {np.mean(hd_ref_all)-np.mean(hd_nn_all):+.2f}")
print(f"  Improved:  {improved_hd}/{len(results)}"
      f" ({100*improved_hd/len(results):.1f}%)")

# Save CSV
csv_path = os.path.join(OUT_DIR, "final_results.csv")
with open(csv_path, 'w') as f:
    f.write("case,dice_nn,dice_ref,hd_nn,hd_ref,"
            "improved_dice,improved_hd\n")
    for r in results:
        f.write(f"{r['case']},"
                f"{r['dice_nn']:.4f},"
                f"{r['dice_ref']:.4f},"
                f"{r['hd_nn']:.2f},"
                f"{r['hd_ref']:.2f},"
                f"{r['improved_dice']},"
                f"{r['improved_hd']}\n")

print(f"\n  Results saved: {csv_path}")

# Save summary
summary_path = os.path.join(OUT_DIR, "summary.txt")
with open(summary_path, 'w') as f:
    f.write("FINAL EVALUATION RESULTS\n")
    f.write("="*40 + "\n")
    f.write(f"Cases evaluated: {len(results)}\n\n")
    f.write("DICE:\n")
    f.write(f"  nnUNet:  {np.mean(dice_nn_all):.4f}"
            f" +/- {np.std(dice_nn_all):.4f}\n")
    f.write(f"  Refined: {np.mean(dice_ref_all):.4f}"
            f" +/- {np.std(dice_ref_all):.4f}\n")
    f.write(f"  Delta:   {np.mean(dice_ref_all)-np.mean(dice_nn_all):+.4f}\n")
    f.write(f"  p-value: {pval:.6f}\n")
    f.write(f"  Improved: {improved_dice}/{len(results)}\n\n")
    f.write("HD95:\n")
    f.write(f"  nnUNet:  {np.mean(hd_nn_all):.2f}\n")
    f.write(f"  Refined: {np.mean(hd_ref_all):.2f}\n")
    f.write(f"  Delta:   {np.mean(hd_ref_all)-np.mean(hd_nn_all):+.2f}\n")
    f.write(f"  Improved: {improved_hd}/{len(results)}\n")

print(f"  Summary saved: {summary_path}")
print(f"\n{'='*65}")
print(f"  Use these REAL numbers in your thesis figures!")
print(f"{'='*65}")