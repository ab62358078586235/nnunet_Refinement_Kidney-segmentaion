# convert_all_dicoms.py
# Converts ALL DICOM folders to .nii.gz
# AND matches with segmentation files
# ─────────────────────────────────────────────

import os
import subprocess
import shutil
import json
import nibabel as nib
import numpy as np

print("BATCH DICOM CONVERSION + DATASET PREPARATION")
print("=" * 60)

# ── PATHS ─────────────────────────────────────
DICOM_DIR   = r"D:\nnUNet\dicom_raw"
SEG_DIR     = r"D:\nnUNet\raw_data_segmentation"
DCM2NIIX    = r"C:\Users\ry323\Downloads\dcm2niix_win\dcm2niix.exe"
OUT_IMAGES  = r"D:\nnUNet\refinement_project\dataset_v2\images"
OUT_LABELS  = r"D:\nnUNet\refinement_project\dataset_v2\labels"
TEMP_DIR    = r"D:\nnUNet\temp_converted"
# ──────────────────────────────────────────────

os.makedirs(OUT_IMAGES, exist_ok=True)
os.makedirs(OUT_LABELS, exist_ok=True)
os.makedirs(TEMP_DIR,   exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1: Find all DICOM folders
# ─────────────────────────────────────────────
print("\nSTEP 1: Finding DICOM folders...")

dicom_folders = sorted([
    f for f in os.listdir(DICOM_DIR)
    if os.path.isdir(os.path.join(DICOM_DIR, f))
])

print("Found " + str(len(dicom_folders)) + " DICOM folders:")
for f in dicom_folders:
    print("  " + f)

# ─────────────────────────────────────────────
# STEP 2: Find all segmentation folders
# ─────────────────────────────────────────────
print("\nSTEP 2: Finding segmentation folders...")

seg_folders = sorted([
    f for f in os.listdir(SEG_DIR)
    if os.path.isdir(os.path.join(SEG_DIR, f))
])

print("Found " + str(len(seg_folders)) + " segmentation folders:")
for f in seg_folders:
    print("  " + f)

# ─────────────────────────────────────────────
# STEP 3: Match DICOM to segmentation
# ─────────────────────────────────────────────
print("\nSTEP 3: Matching pairs...")

matched   = []
unmatched = []

for folder in dicom_folders:
    if folder in seg_folders:
        matched.append(folder)
    else:
        unmatched.append(folder)
        print("  NO SEG FOUND: " + folder)

print("Matched pairs  : " + str(len(matched)))
print("Unmatched      : " + str(len(unmatched)))

# ─────────────────────────────────────────────
# STEP 4: Convert + Copy
# ─────────────────────────────────────────────
print("\nSTEP 4: Converting and organizing...")
print("-" * 60)

success  = 0
errors   = []
mapping  = {}

for i, folder_name in enumerate(matched, start=1):

    case_num  = str(i).zfill(4)
    case_name = "case_" + case_num
    new_file  = case_name + ".nii.gz"

    print("\n[" + str(i) + "/" + str(len(matched)) + "] " +
          folder_name + " → " + new_file)

    dicom_path = os.path.join(DICOM_DIR, folder_name)
    seg_folder = os.path.join(SEG_DIR,   folder_name)

    # Clear temp folder
    for f in os.listdir(TEMP_DIR):
        fp = os.path.join(TEMP_DIR, f)
        if os.path.isfile(fp):
            os.remove(fp)

    # ── Convert DICOM → NIfTI ─────────────────
    try:
        cmd = [
            DCM2NIIX,
            "-z", "y",
            "-f", case_name,
            "-o", TEMP_DIR,
            dicom_path
        ]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120
        )

        # Find created .nii.gz files
        nii_files = [
            f for f in os.listdir(TEMP_DIR)
            if f.endswith('.nii.gz')
        ]

        if len(nii_files) == 0:
            print("  ERROR: dcm2niix created no files!")
            print("  Output: " + result.stdout[-200:])
            errors.append(folder_name + " (conversion failed)")
            continue

        # Use first .nii.gz file
        src_img = os.path.join(TEMP_DIR, nii_files[0])
        dst_img = os.path.join(OUT_IMAGES, new_file)

        # Verify image loads
        img_nii  = nib.load(src_img)
        img_data = img_nii.get_fdata()
        print("  Image shape : " + str(img_data.shape))

        # Save image
        shutil.copy2(src_img, dst_img)
        print("  Image saved : " + new_file + " ✅")

    except Exception as e:
        print("  IMAGE ERROR: " + str(e))
        errors.append(folder_name + " (image error: " + str(e) + ")")
        continue

    # ── Copy + Fix Segmentation ───────────────
    try:
        # Find .nii file in segmentation folder
        seg_files = [
            f for f in os.listdir(seg_folder)
            if f.endswith('.nii') or f.endswith('.nii.gz')
        ]

        if len(seg_files) == 0:
            print("  ERROR: No segmentation file found!")
            errors.append(folder_name + " (no seg file)")
            continue

        src_seg  = os.path.join(seg_folder, seg_files[0])
        dst_seg  = os.path.join(OUT_LABELS, new_file)

        # Load and verify segmentation
        seg_nii  = nib.load(src_seg)
        seg_data = seg_nii.get_fdata()
        unique   = np.unique(seg_data)
        print("  Seg shape   : " + str(seg_data.shape))
        print("  Seg values  : " + str(unique))

        # Make binary
        seg_bin = (seg_data > 0).astype(np.uint8)
        kidney  = np.sum(seg_bin)
        print("  Kidney voxels: " + str(kidney))

        # Save label
        nib.save(
            nib.Nifti1Image(
                seg_bin,
                seg_nii.affine,
                seg_nii.header
            ),
            dst_seg
        )
        print("  Label saved : " + new_file + " ✅")

        # Record mapping
        mapping[case_name] = {
            "original_folder"  : folder_name,
            "image_file"       : new_file,
            "label_file"       : new_file,
            "original_seg_file": seg_files[0],
            "image_shape"      : list(img_data.shape),
            "kidney_voxels"    : int(kidney),
        }
        success += 1

    except Exception as e:
        print("  SEG ERROR: " + str(e))
        errors.append(folder_name + " (seg error: " + str(e) + ")")

# ─────────────────────────────────────────────
# STEP 5: Save mapping CSV and JSON
# ─────────────────────────────────────────────
import csv

# JSON mapping
json_path = r"D:\nnUNet\refinement_project\dataset_v2\case_mapping.json"
with open(json_path, 'w') as f:
    json.dump(mapping, f, indent=2)
print("\nMapping JSON saved: " + json_path)

# CSV mapping (easy to read in Excel)
csv_path = r"D:\nnUNet\refinement_project\dataset_v2\case_mapping.csv"
with open(csv_path, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow([
        "case_name", "original_folder",
        "image_shape", "kidney_voxels"
    ])
    for case, info in mapping.items():
        writer.writerow([
            case,
            info["original_folder"],
            str(info["image_shape"]),
            info["kidney_voxels"]
        ])
print("Mapping CSV saved : " + csv_path)

# Clean up temp
shutil.rmtree(TEMP_DIR)

# ─────────────────────────────────────────────
# FINAL SUMMARY
# ─────────────────────────────────────────────
print()
print("=" * 60)
print("CONVERSION COMPLETE!")
print("=" * 60)
print("Successfully converted: " + str(success))
print("Errors                : " + str(len(errors)))

if errors:
    print("\nFailed cases:")
    for e in errors:
        print("  ❌ " + e)

print()
print("Images: " + OUT_IMAGES)
print("Labels: " + OUT_LABELS)
print()

# List all files
files = sorted(os.listdir(OUT_IMAGES))
print("Files created (" + str(len(files)) + " cases):")
for f in files:
    img_sz = os.path.getsize(os.path.join(OUT_IMAGES, f))
    lbl_sz = os.path.getsize(os.path.join(OUT_LABELS, f))
    orig   = mapping.get(f.replace('.nii.gz',''), {}).get('original_folder','?')
    print("  " + f +
          "  img=" + str(round(img_sz/1024)) + "KB" +
          "  lbl=" + str(round(lbl_sz/1024)) + "KB" +
          "  ← " + orig)

print()
print("NEXT STEP: Run nnUNet preprocessing!")
print("nnUNetv2_plan_and_preprocess -d 1 --verify_dataset_integrity")