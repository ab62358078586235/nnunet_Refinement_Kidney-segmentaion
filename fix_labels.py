# fix_labels.py
# Resamples ALL label files to match their corresponding image affine
# Run once: python fix_labels.py

import os
import glob
import numpy as np
import nibabel as nib
from scipy.ndimage import affine_transform

IMAGE_DIR   = r"D:\nnUNet\refinement_project\dataset_v2\images"
LABEL_DIR   = r"D:\nnUNet\refinement_project\dataset_v2\labels"
OUTPUT_DIR  = r"D:\nnUNet\refinement_project\dataset_v2\labels_fixed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def resample_label_to_image(img_path, lbl_path, out_path):
    img_nib = nib.load(img_path)
    lbl_nib = nib.load(lbl_path)

    img_affine = img_nib.affine
    lbl_affine = lbl_nib.affine
    img_shape  = img_nib.shape[:3]

    lbl_data = np.asarray(lbl_nib.dataobj).astype(np.float32)

    # Compute transform: label voxel → world → image voxel
    # T = inv(img_affine) @ lbl_affine
    M = np.linalg.inv(img_affine) @ lbl_affine

    # Extract 3x3 rotation/scale and offset
    A      = M[:3, :3]
    offset = M[:3,  3]

    # Resample
    resampled = affine_transform(
        lbl_data,
        matrix=A,
        offset=offset,
        output_shape=img_shape,
        order=0,          # nearest neighbour — keeps binary mask clean
        mode='constant',
        cval=0.0
    )

    binary = (resampled > 0.5).astype(np.uint8)

    # Save with image affine
    out_nib = nib.Nifti1Image(binary, img_affine, img_nib.header)
    nib.save(out_nib, out_path)
    return binary.sum()

# Process all cases
label_files = sorted(glob.glob(os.path.join(LABEL_DIR, "case_*.nii.gz")))
print(f"Found {len(label_files)} label files")
print("-" * 50)

fixed = 0
skipped = 0

for lbl_path in label_files:
    case_name = os.path.basename(lbl_path)
    img_path  = os.path.join(IMAGE_DIR, case_name)
    out_path  = os.path.join(OUTPUT_DIR, case_name)

    if not os.path.isfile(img_path):
        print(f"[SKIP] No image found for {case_name}")
        skipped += 1
        continue

    try:
        # Check if affines already match
        img_nib = nib.load(img_path)
        lbl_nib = nib.load(lbl_path)
        if np.allclose(img_nib.affine, lbl_nib.affine, atol=0.1):
            # Already aligned — just copy
            import shutil
            shutil.copy(lbl_path, out_path)
            print(f"[OK]   {case_name} — already aligned, copied")
        else:
            n_vox = resample_label_to_image(img_path, lbl_path, out_path)
            print(f"[FIX]  {case_name} — resampled, kidney voxels: {n_vox}")
            fixed += 1
    except Exception as e:
        print(f"[ERR]  {case_name} — {e}")

print("-" * 50)
print(f"Done. Fixed: {fixed}, Skipped: {skipped}, "
      f"Total processed: {len(label_files) - skipped}")
print(f"Fixed labels saved to: {OUTPUT_DIR}")