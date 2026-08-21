import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

data_dir = "D:/nnUNet/refinement_project/dataset"
refined_dir = "D:/nnUNet/refinement_project/refined_output_augmented"

def dice_score(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    intersection = np.sum((pred == 1) & (gt == 1))
    return (2.0 * intersection) / (np.sum(pred) + np.sum(gt) + 1e-8)

cases = sorted(os.listdir(os.path.join(data_dir, "images")))
test_cases = cases[7:]

nnunet_scores = []
refined_scores = []
labels = []

for case in test_cases:

    gt = nib.load(os.path.join(data_dir, "labels", case)).get_fdata()
    pred = nib.load(os.path.join(data_dir, "preds", case)).get_fdata()
    refined = nib.load(os.path.join(refined_dir, case)).get_fdata()

    nnunet_scores.append(dice_score(pred, gt))
    refined_scores.append(dice_score(refined, gt))
    labels.append(case.replace(".nii.gz", ""))

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(10,6))
plt.bar(x - width/2, nnunet_scores, width, label="nnUNet")
plt.bar(x + width/2, refined_scores, width, label="Refined")

plt.xticks(x, labels, rotation=30)
plt.ylim(0.45, 0.7)
plt.legend()
plt.grid(axis='y', linestyle='--')

output_path = os.path.join(refined_dir, "dice_plot.png")
plt.savefig(output_path, dpi=300)

print("Saved:", output_path)
plt.show()