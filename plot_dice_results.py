import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

# 🔷 Paths (UPDATE if needed)
data_dir = "D:/nnUNet/refinement_project/dataset"
refined_dir = "D:/nnUNet/refinement_project/refined_output"

# 🔷 Dice function
def dice_score(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    intersection = np.sum((pred == 1) & (gt == 1))
    return (2.0 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-8)

# 🔷 Load cases
cases = sorted(os.listdir(os.path.join(data_dir, "images")))
test_cases = cases[7:]   # cases 8–13

nnunet_scores = []
refined_scores = []
case_labels = []

print("\n===== COMPUTING DICE SCORES =====\n")

for case in test_cases:

    gt_path = os.path.join(data_dir, "labels", case)
    pred_path = os.path.join(data_dir, "preds", case)
    refined_path = os.path.join(refined_dir, case)

    # Load volumes
    gt = nib.load(gt_path).get_fdata()
    pred = nib.load(pred_path).get_fdata()
    refined = nib.load(refined_path).get_fdata()

    # Compute Dice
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
    case_labels.append(case.replace(".nii.gz", ""))

# 🔷 Mean values (important for thesis)
mean_pred = np.mean(nnunet_scores)
mean_refined = np.mean(refined_scores)
mean_improvement = mean_refined - mean_pred

print("\n===== MEAN RESULTS =====")
print(f"Mean nnUNet Dice  : {mean_pred:.4f}")
print(f"Mean Refined Dice : {mean_refined:.4f}")
print(f"Mean Improvement  : {mean_improvement:.4f}")

# 🔷 Create Bar Plot (ONLY nnUNet vs Refined)

x = np.arange(len(case_labels))
width = 0.35

plt.figure(figsize=(10, 6))

plt.bar(x - width/2, nnunet_scores, width, label="nnUNet")
plt.bar(x + width/2, refined_scores, width, label="Refined")

# 🔷 Labels and styling
plt.xlabel("Test Cases")
plt.ylabel("Dice Score")
plt.title("Comparison of Dice Scores Before and After Refinement")
plt.xticks(x, case_labels, rotation=30)

# 🔷 IMPORTANT: Zoom to show small differences
plt.ylim(0.45, 0.65)

plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.6)

# 🔷 Save figure
output_path = "dice_comparison_plot_clean.png"
plt.tight_layout()
plt.savefig(output_path, dpi=300)

print(f"\nPlot saved as: {output_path}")

plt.show()