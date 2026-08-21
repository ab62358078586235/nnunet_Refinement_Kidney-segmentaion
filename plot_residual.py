import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

# 🔷 Paths
data_dir = "D:/nnUNet/refinement_project/dataset"
refined_dir = "D:/nnUNet/refinement_project/refined_output_residual"

# 🔷 Dice function
def dice_score(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    intersection = np.sum((pred == 1) & (gt == 1))
    return (2.0 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-8)

# 🔷 Load cases
cases = sorted(os.listdir(os.path.join(data_dir, "images")))
test_cases = cases[7:]

nnunet_scores = []
refined_scores = []
labels = []

print("\n===== COMPUTING DICE SCORES =====\n")

for case in test_cases:

    gt = nib.load(os.path.join(data_dir, "labels", case)).get_fdata()
    pred = nib.load(os.path.join(data_dir, "preds", case)).get_fdata()
    refined = nib.load(os.path.join(refined_dir, case)).get_fdata()

    dice_pred = dice_score(pred, gt)
    dice_refined = dice_score(refined, gt)
    improvement = dice_refined - dice_pred

    print(f"{case}")
    print(f"  nnUNet Dice   : {dice_pred:.4f}")
    print(f"  Refined Dice  : {dice_refined:.4f}")
    print(f"  Improvement   : {improvement:.4f}")
    print("-" * 30)

    nnunet_scores.append(dice_pred)
    refined_scores.append(dice_refined)
    labels.append(case.replace(".nii.gz", ""))

# 🔷 Plot
x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(10,6))

plt.bar(x - width/2, nnunet_scores, width, label="nnUNet")
plt.bar(x + width/2, refined_scores, width, label="Residual Refinement")

plt.xlabel("Test Cases")
plt.ylabel("Dice Score")
plt.title("Dice Score Comparison: nnUNet vs Residual Refinement")
plt.xticks(x, labels, rotation=30)

# 🔷 Zoom for clarity
plt.ylim(0.45, 0.7)

plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.6)

# 🔷 Save plot
output_path = os.path.join(refined_dir, "dice_plot.png")
plt.tight_layout()
plt.savefig(output_path, dpi=300)

print(f"\nPlot saved as: {output_path}")

plt.show()