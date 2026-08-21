import os
import numpy as np
import nibabel as nib
import csv

def dice_score(pred, gt):
    intersection = np.sum((pred == 1) & (gt == 1))
    return (2.0 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-8)

data_dir = "D:/nnUNet/refinement_project/dataset"
refined_dir = "D:/nnUNet/refinement_project/refined_output_residual"

cases = sorted(os.listdir(os.path.join(data_dir, "images")))
test_cases = cases[7:]

print("\n===== EVALUATION RESULTS (RESIDUAL) =====\n")

results = []

for case in test_cases:

    gt_path = os.path.join(data_dir, "labels", case)
    pred_path = os.path.join(data_dir, "preds", case)
    refined_path = os.path.join(refined_dir, case)

    # Load data
    gt = nib.load(gt_path).get_fdata()
    pred = nib.load(pred_path).get_fdata()
    refined = nib.load(refined_path).get_fdata()

    # Binarize
    pred = (pred > 0).astype(np.uint8)
    refined = (refined > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    # Dice
    dice_pred = dice_score(pred, gt)
    dice_refined = dice_score(refined, gt)
    improvement = dice_refined - dice_pred

    # Print
    print(f"{case}")
    print(f"  nnUNet Dice   : {dice_pred:.4f}")
    print(f"  Refined Dice  : {dice_refined:.4f}")
    print(f"  Improvement   : {improvement:.4f}")
    print("-" * 30)

    # Store
    results.append([case, dice_pred, dice_refined, improvement])

# 🔷 Mean values (VERY IMPORTANT for thesis)
mean_pred = np.mean([r[1] for r in results])
mean_refined = np.mean([r[2] for r in results])
mean_improvement = np.mean([r[3] for r in results])

print("\n===== MEAN RESULTS =====")
print(f"Mean nnUNet Dice  : {mean_pred:.4f}")
print(f"Mean Refined Dice : {mean_refined:.4f}")
print(f"Mean Improvement  : {mean_improvement:.4f}")

# 🔷 Save to CSV (for Google Sheets)
csv_path = "dice_results_residual.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Case ID", "nnUNet Dice", "Refined Dice", "Improvement"])
    writer.writerows(results)

print(f"\nResults saved to {csv_path}")
print("\nDone")
