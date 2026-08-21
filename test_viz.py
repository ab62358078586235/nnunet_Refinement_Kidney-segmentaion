# test_viz.py — debug visualization step by step
import os
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend
import matplotlib.pyplot as plt

print("Step 1: Imports OK")

DATA_DIR    = "D:/nnUNet/refinement_project/dataset"
PRED_DIR    = "D:/nnUNet/refinement_project/dataset/preds"
REFINED_DIR = "D:/nnUNet/refinement_project/results/refined_v2"
OUTPUT_DIR  = "D:/nnUNet/refinement_project/results/visualizations"

os.makedirs(OUTPUT_DIR, exist_ok=True)
print("Step 2: Directories OK")

# Check all paths exist
cases = sorted(os.listdir(os.path.join(DATA_DIR, "images")))
test_cases = cases[7:]
print(f"Step 3: Test cases = {test_cases}")

case = test_cases[0]
print(f"Step 4: Testing with {case}")

# Check files exist
img_path     = os.path.join(DATA_DIR, "images", case)
pred_path    = os.path.join(PRED_DIR, case)
refined_path = os.path.join(REFINED_DIR, case)
gt_path      = os.path.join(DATA_DIR, "labels", case)

print(f"  img exists     : {os.path.exists(img_path)}")
print(f"  pred exists    : {os.path.exists(pred_path)}")
print(f"  refined exists : {os.path.exists(refined_path)}")
print(f"  gt exists      : {os.path.exists(gt_path)}")

# Load
print("Step 5: Loading volumes...")
img     = nib.load(img_path).get_fdata().astype(np.float32)
nnunet  = nib.load(pred_path).get_fdata().astype(np.float32)
refined = nib.load(refined_path).get_fdata().astype(np.float32)
gt      = nib.load(gt_path).get_fdata().astype(np.float32)

print(f"  img shape    : {img.shape}")
print(f"  nnunet shape : {nnunet.shape}")
print(f"  refined shape: {refined.shape}")
print(f"  gt shape     : {gt.shape}")

# Normalize
print("Step 6: Normalizing...")
p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
img = np.clip(img, p1, p99)
img = (img - p1) / (p99 - p1 + 1e-8)

# Find best slice
kidney_per_slice = [np.sum(gt[:, :, z] > 0) for z in range(gt.shape[2])]
best_z = int(np.argmax(kidney_per_slice))
print(f"Step 7: Best slice = {best_z}")

# Extract slices
img_s     = img[:, :, best_z].T
nnunet_s  = nnunet[:, :, best_z].T
refined_s = refined[:, :, best_z].T
gt_s      = gt[:, :, best_z].T

print(f"  slice shape  : {img_s.shape}")
print(f"  gt kidney px : {(gt_s > 0).sum()}")

# Create simple test figure
print("Step 8: Creating figure...")
fig, axes = plt.subplots(1, 4, figsize=(20, 5))
fig.patch.set_facecolor('black')

axes[0].imshow(img_s,     cmap='gray', origin='upper')
axes[0].set_title('MRI',         color='white')
axes[0].axis('off')

axes[1].imshow(img_s,     cmap='gray', origin='upper')
axes[1].imshow(nnunet_s,  cmap='Blues', alpha=0.4, origin='upper')
axes[1].set_title('nnUNet',      color='white')
axes[1].axis('off')

axes[2].imshow(img_s,     cmap='gray', origin='upper')
axes[2].imshow(refined_s, cmap='Oranges', alpha=0.4, origin='upper')
axes[2].set_title('Refined',     color='white')
axes[2].axis('off')

axes[3].imshow(img_s,     cmap='gray', origin='upper')
axes[3].imshow(gt_s,      cmap='Greens', alpha=0.4, origin='upper')
axes[3].set_title('Ground Truth', color='white')
axes[3].axis('off')

plt.tight_layout()

# Save
out_path = os.path.join(OUTPUT_DIR, "test_figure.png")
plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='black')
plt.close()

print(f"Step 9: Saved to {out_path}")
print(f"  File exists: {os.path.exists(out_path)}")
print(f"  File size  : {os.path.getsize(out_path)} bytes")
print("\nSUCCESS — visualization working!")