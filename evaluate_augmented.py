import os
import numpy as np
import nibabel as nib
import csv

def dice_score(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    intersection = np.sum((pred == 1) & (gt == 1))
    return (2.0 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-8)

data_dir = "D:/nnUNet/refinement_project/dataset"
refined_dir = "D:/nnUNet/refinement_project/refined_output_residual"

cases = sorted(os.listdir(os.path.join(data_dir, "images")))
test_cases = cases[7:]

results = []

for case in test_cases:

    gt = nib.load(os.path.join(data_dir, "labels", case)).get_fdata()
    pred = nib.load(os.path.join(data_dir, "preds", case)).get_fdata()
    refined = nib.load(os.path.join(refined_dir, case)).get_fdata()

    dice_pred = dice_score(pred, gt)
    dice_refined = dice_score(refined, gt)
    improvement = dice_refined - dice_pred

    print(case, dice_pred, dice_refined, improvement)

    results.append([case, dice_pred, dice_refined, improvement])

csv_path = os.path.join(refined_dir, "dice_results.csv")

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Case ID", "nnUNet Dice", "Refined Dice", "Improvement"])
    writer.writerows(results)

print("Saved:", csv_path)