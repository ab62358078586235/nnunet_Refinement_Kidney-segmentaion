# fix_affines.py
# Copies image affine/header to segmentation
# Fixes origin, direction and spacing mismatches
# ─────────────────────────────────────────────

import os
import numpy as np
import nibabel as nib

IMAGES_DIR = r"D:\nnUNet\nnUNet_raw\Dataset002_Kidney\imagesTr"
LABELS_DIR = r"D:\nnUNet\nnUNet_raw\Dataset002_Kidney\labelsTr"

print("FIXING AFFINE MISMATCHES...")
print("=" * 50)

# Get all image files
img_files = sorted([
    f for f in os.listdir(IMAGES_DIR)
    if f.endswith('.nii.gz')
])

fixed   = 0
skipped = 0
errors  = []

for img_file in img_files:
    # Get corresponding label name
    # Image: KIDNEY_0001_0000.nii.gz
    # Label: KIDNEY_0001.nii.gz
    lbl_file = img_file.replace('_0000.nii.gz', '.nii.gz')

    img_path = os.path.join(IMAGES_DIR, img_file)
    lbl_path = os.path.join(LABELS_DIR, lbl_file)

    if not os.path.exists(lbl_path):
        print("MISSING: " + lbl_file)
        continue

    try:
        # Load both
        img_nii = nib.load(img_path)
        lbl_nii = nib.load(lbl_path)

        img_data = img_nii.get_fdata()
        lbl_data = lbl_nii.get_fdata()

        # Check if affines match
        affines_match = np.allclose(
            img_nii.affine,
            lbl_nii.affine,
            atol=0.01
        )

        if affines_match:
            skipped += 1
            continue

        # Fix: copy image affine to label
        print("Fixing: " + lbl_file)
        print("  Old origin: " + str(lbl_nii.affine[:3, 3]))
        print("  New origin: " + str(img_nii.affine[:3, 3]))

        # Create new label with image's affine
        fixed_lbl = nib.Nifti1Image(
            (lbl_data > 0).astype(np.uint8),
            img_nii.affine,    # use IMAGE affine
            img_nii.header     # use IMAGE header
        )

        # Save fixed label
        nib.save(fixed_lbl, lbl_path)
        fixed += 1
        print("  FIXED ✅")

    except Exception as e:
        print("ERROR on " + img_file + ": " + str(e))
        errors.append(img_file)

print()
print("=" * 50)
print("DONE!")
print("Fixed  : " + str(fixed))
print("OK     : " + str(skipped))
print("Errors : " + str(len(errors)))

if errors:
    print("Failed:")
    for e in errors:
        print("  ❌ " + e)

print()
print("Now run nnUNet preprocessing again!")